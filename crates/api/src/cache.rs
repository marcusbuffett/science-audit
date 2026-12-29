use bytes::Bytes;
use sqlx::{PgConnection, PgPool};
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};
use tokio::sync::watch;

struct Entry {
    bytes: Bytes,
    inserted_at: Instant,
    soft_expires: Instant,
    hard_expires: Instant,
}

#[derive(Clone)]
pub enum CacheHit {
    Fresh(Bytes),
    Stale(Bytes),
}

struct BucketInner {
    entries: HashMap<String, Entry>,
    total_bytes: usize,
}

pub struct CacheBucket {
    inner: RwLock<BucketInner>,
    inflight: Mutex<HashMap<String, Arc<watch::Sender<bool>>>>,
    max_entries: usize,
    max_bytes: usize,
}

struct InFlightGuard<'a> {
    map: &'a Mutex<HashMap<String, Arc<watch::Sender<bool>>>>,
    key: String,
    tx: Arc<watch::Sender<bool>>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.map.lock() {
            if let Some(existing) = guard.get(&self.key) {
                if Arc::ptr_eq(existing, &self.tx) {
                    guard.remove(&self.key);
                }
            }
        }
        let _ = self.tx.send(true);
    }
}

impl CacheBucket {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: RwLock::new(BucketInner {
                entries: HashMap::new(),
                total_bytes: 0,
            }),
            inflight: Mutex::new(HashMap::new()),
            max_entries,
            max_bytes,
        }
    }

    pub fn get_state(&self, key: &str) -> Option<CacheHit> {
        let now = Instant::now();
        let guard = self.inner.read().ok()?;
        let entry = guard.entries.get(key)?;
        if now <= entry.soft_expires {
            Some(CacheHit::Fresh(entry.bytes.clone()))
        } else if now <= entry.hard_expires {
            Some(CacheHit::Stale(entry.bytes.clone()))
        } else {
            None
        }
    }

    pub fn get(&self, key: &str) -> Option<Bytes> {
        match self.get_state(key) {
            Some(CacheHit::Fresh(b)) => Some(b),
            _ => None,
        }
    }

    pub fn insert(&self, key: String, bytes: Bytes, ttl: Duration) {
        self.insert_swr(key, bytes, ttl, ttl);
    }

    pub fn insert_swr(&self, key: String, bytes: Bytes, soft_ttl: Duration, hard_ttl: Duration) {
        let size = bytes.len();
        if size > self.max_bytes {
            return;
        }
        let now = Instant::now();
        if let Ok(mut guard) = self.inner.write() {
            if let Some(old) = guard.entries.remove(&key) {
                guard.total_bytes = guard.total_bytes.saturating_sub(old.bytes.len());
            }
            if guard.entries.len() >= self.max_entries || guard.total_bytes + size > self.max_bytes
            {
                // First prune expired entries.
                let mut reclaimed = 0usize;
                guard.entries.retain(|_, v| {
                    if v.hard_expires > now {
                        true
                    } else {
                        reclaimed += v.bytes.len();
                        false
                    }
                });
                guard.total_bytes = guard.total_bytes.saturating_sub(reclaimed);
            }
            if guard.entries.len() >= self.max_entries || guard.total_bytes + size > self.max_bytes
            {
                // Evict oldest entries first until within budget.
                let mut by_age: Vec<(String, Instant)> = guard
                    .entries
                    .iter()
                    .map(|(k, v)| (k.clone(), v.inserted_at))
                    .collect();
                by_age.sort_unstable_by_key(|(_, ts)| *ts);
                let target_entries = (self.max_entries * 3) / 4;
                let target_bytes = (self.max_bytes * 3) / 4;
                for (k, _) in by_age {
                    if guard.entries.len() < target_entries
                        && guard.total_bytes + size <= target_bytes
                    {
                        break;
                    }
                    if let Some(removed) = guard.entries.remove(&k) {
                        guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes.len());
                    }
                }
            }
            guard.total_bytes += size;
            guard.entries.insert(
                key,
                Entry {
                    bytes,
                    inserted_at: now,
                    soft_expires: now + soft_ttl,
                    hard_expires: now + hard_ttl.max(soft_ttl),
                },
            );
        }
    }

    /// Singleflight coalescing loader: concurrent misses for the same key wait for one loader.
    pub async fn get_or_try_load<E, F, Fut>(
        &self,
        key: &str,
        soft_ttl: Duration,
        hard_ttl: Duration,
        loader: F,
    ) -> Result<Bytes, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Bytes, E>>,
    {
        self.singleflight(key, || async {
            let bytes = loader().await?;
            self.insert_swr(key.to_owned(), bytes.clone(), soft_ttl, hard_ttl);
            Ok(bytes)
        })
        .await
    }

    async fn singleflight<E, F, Fut>(&self, key: &str, loader: F) -> Result<Bytes, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Bytes, E>>,
    {
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }

        // Loop handles waiting on an existing in-flight request, then falling back to loading if it failed.
        let mut loader_opt = Some(loader);
        loop {
            enum Role {
                Leader(Arc<watch::Sender<bool>>),
                Waiter(watch::Receiver<bool>),
            }

            let role = {
                let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(hit) = self.get(key) {
                    return Ok(hit);
                }
                if let Some(existing) = map.get(key) {
                    // Subscribe while holding the lock so we can never miss completion.
                    Role::Waiter(existing.subscribe())
                } else {
                    let (tx, _rx) = watch::channel(false);
                    let tx = Arc::new(tx);
                    map.insert(key.to_owned(), Arc::clone(&tx));
                    Role::Leader(tx)
                }
            };

            match role {
                Role::Waiter(mut rx) => {
                    if !*rx.borrow() {
                        let _ = rx.changed().await;
                    }
                    if let Some(hit) = self.get(key) {
                        return Ok(hit);
                    }
                    // If the leader failed or was cancelled, retry or become leader.
                    if loader_opt.is_none() {
                        unreachable!();
                    }
                }
                Role::Leader(tx) => {
                    let _guard = InFlightGuard {
                        map: &self.inflight,
                        key: key.to_owned(),
                        tx,
                    };
                    let f = loader_opt.take().expect("loader invoked once");
                    return f().await;
                }
            }
        }
    }

    /// Try to claim a background refresh slot for a stale SWR entry. Returns None if already refreshing.
    pub fn try_begin_refresh(self: &Arc<Self>, key: &str) -> Option<OwnedRefreshGuard> {
        let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(key) {
            return None;
        }
        let (tx, _rx) = watch::channel(false);
        let tx = Arc::new(tx);
        map.insert(key.to_owned(), Arc::clone(&tx));
        Some(OwnedRefreshGuard {
            bucket: Arc::clone(self),
            key: key.to_owned(),
            tx,
        })
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.inner.read().map(|g| g.entries.len()).unwrap_or(0)
    }
}

pub struct OwnedRefreshGuard {
    bucket: Arc<CacheBucket>,
    key: String,
    tx: Arc<watch::Sender<bool>>,
}

impl Drop for OwnedRefreshGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.bucket.inflight.lock() {
            if let Some(existing) = guard.get(&self.key) {
                if Arc::ptr_eq(existing, &self.tx) {
                    guard.remove(&self.key);
                }
            }
        }
        let _ = self.tx.send(true);
    }
}

pub struct NegativeCache {
    entries: RwLock<HashMap<String, Instant>>,
    max_entries: usize,
}

impl NegativeCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            max_entries,
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        let now = Instant::now();
        self.entries
            .read()
            .ok()
            .and_then(|g| g.get(key).copied())
            .is_some_and(|exp| exp > now)
    }

    pub fn insert(&self, key: String, ttl: Duration) {
        let now = Instant::now();
        if let Ok(mut guard) = self.entries.write() {
            if guard.len() >= self.max_entries {
                guard.retain(|_, exp| *exp > now);
                if guard.len() >= self.max_entries {
                    let drop_n = guard.len() / 3 + 1;
                    let keys: Vec<String> = guard.keys().take(drop_n).cloned().collect();
                    for k in keys {
                        guard.remove(&k);
                    }
                }
            }
            guard.insert(key, now + ttl);
        }
    }
}

/// Partitioned application cache with singleflight coalescing, SWR support, byte caps, and negative 404 caching.
pub struct AppCache {
    /// Core hot keys (overview, default list, options, concentration, static SSR HTML, default OG).
    /// Isolated so search or random-ID floods can never evict them.
    pub core: Arc<CacheBucket>,
    /// Per-finding and per-paper JSON & SSR HTML.
    pub entities: Arc<CacheBucket>,
    /// Filtered / searched list results.
    pub queries: Arc<CacheBucket>,
    /// Rendered 1200x630 OG PNG images (strictly byte-bounded).
    pub og_png: Arc<CacheBucket>,
    /// Short-TTL negative cache for 404 NotFound responses.
    pub negative: Arc<NegativeCache>,
}

impl AppCache {
    pub fn new() -> Self {
        Self {
            core: Arc::new(CacheBucket::new(64, 16 * 1024 * 1024)),
            entities: Arc::new(CacheBucket::new(4096, 96 * 1024 * 1024)),
            queries: Arc::new(CacheBucket::new(1024, 48 * 1024 * 1024)),
            og_png: Arc::new(CacheBucket::new(384, 48 * 1024 * 1024)),
            negative: Arc::new(NegativeCache::new(8192)),
        }
    }
}

/// Helper for SWR loading on a core bucket:
/// - Fresh hit -> returns immediately
/// - Stale hit -> returns stale immediately and triggers at most one background refresh
/// - Cold miss -> singleflight coalesced load
pub async fn get_or_load_swr<E, F, Fut>(
    bucket: &Arc<CacheBucket>,
    key: &str,
    soft_ttl: Duration,
    hard_ttl: Duration,
    loader: F,
) -> Result<Bytes, E>
where
    E: Send + 'static,
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
{
    load_swr(bucket, key, || {
        let cache = Arc::clone(bucket);
        let owned_key = key.to_owned();
        async move {
            let bytes = loader().await?;
            cache.insert_swr(owned_key, bytes.clone(), soft_ttl, hard_ttl);
            Ok(bytes)
        }
    })
    .await
}

async fn load_swr<E, F, Fut>(bucket: &Arc<CacheBucket>, key: &str, loader: F) -> Result<Bytes, E>
where
    E: Send + 'static,
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
{
    match bucket.get_state(key) {
        Some(CacheHit::Fresh(b)) => Ok(b),
        Some(CacheHit::Stale(b)) => {
            if let Some(guard) = bucket.try_begin_refresh(key) {
                let refresh = loader();
                tokio::spawn(async move {
                    let _guard = guard;
                    let _ = refresh.await;
                });
            }
            Ok(b)
        }
        None => bucket.singleflight(key, loader).await,
    }
}

type SnapshotLoader =
    fn(&mut PgConnection) -> Pin<Box<dyn Future<Output = Result<Bytes, sqlx::Error>> + Send + '_>>;

struct SharedSnapshot {
    pool: PgPool,
    bucket: Arc<CacheBucket>,
    key: &'static str,
    soft_ttl: Duration,
    hard_ttl: Duration,
    db_soft_ttl: Duration,
    loader: SnapshotLoader,
}

pub async fn get_or_load_shared_snapshot(
    pool: &PgPool,
    bucket: &Arc<CacheBucket>,
    key: &'static str,
    soft_ttl: Duration,
    hard_ttl: Duration,
    db_soft_ttl: Duration,
    loader: SnapshotLoader,
) -> Result<Bytes, crate::ApiError> {
    Ok(load_swr(bucket, key, || {
        SharedSnapshot {
            pool: pool.clone(),
            bucket: Arc::clone(bucket),
            key,
            soft_ttl,
            hard_ttl,
            db_soft_ttl,
            loader,
        }
        .load()
    })
    .await?)
}

fn snapshot_remaining(ttl: Duration, age_secs: f64) -> Duration {
    ttl.saturating_sub(Duration::from_secs_f64(
        age_secs.clamp(0.0, ttl.as_secs_f64()),
    ))
}

impl SharedSnapshot {
    fn remember(&self, bytes: Bytes, remaining: Duration) -> Bytes {
        self.bucket.insert_swr(
            self.key.to_owned(),
            bytes.clone(),
            self.soft_ttl.min(remaining),
            self.hard_ttl,
        );
        bytes
    }

    async fn read(
        &self,
        conn: impl sqlx::PgExecutor<'_>,
    ) -> Result<Option<(Bytes, Duration)>, sqlx::Error> {
        let row = sqlx::query_as::<_, (Vec<u8>, f64)>(
            "SELECT payload, EXTRACT(EPOCH FROM (statement_timestamp() - updated_at))::float8
             FROM public.api_cached_snapshots WHERE cache_key = $1",
        )
        .bind(self.key)
        .fetch_optional(conn)
        .await?;
        Ok(row.map(|(payload, age)| {
            (
                Bytes::from(payload),
                snapshot_remaining(self.db_soft_ttl, age),
            )
        }))
    }

    async fn load(self) -> Result<Bytes, sqlx::Error> {
        let row = self.read(&self.pool).await;
        match row {
            Ok(Some((bytes, remaining))) if !remaining.is_zero() => {
                Ok(self.remember(bytes, remaining))
            }
            Ok(Some((bytes, _))) => {
                let stale = self.remember(bytes, Duration::from_secs(30));
                let fallback = stale.clone();
                tokio::spawn(async move {
                    if let Err(error) = self.refresh(Some(fallback)).await {
                        tracing::warn!(key = self.key, %error, "snapshot refresh failed");
                    }
                });
                Ok(stale)
            }
            Ok(None) => self.refresh(None).await,
            Err(sqlx::Error::Database(err)) if err.code().as_deref() == Some("42P01") => {
                let mut tx = self.pool.begin().await?;
                let bytes = (self.loader)(&mut tx).await?;
                tx.commit().await?;
                Ok(self.remember(bytes, self.soft_ttl))
            }
            Err(err) => Err(err),
        }
    }

    async fn refresh(&self, stale: Option<Bytes>) -> Result<Bytes, sqlx::Error> {
        let mut tx = self.pool.begin().await?;
        if let Some(stale) = stale {
            let locked = sqlx::query_scalar::<_, bool>(
                "SELECT pg_try_advisory_xact_lock(hashtextextended($1, 0))",
            )
            .bind(self.key)
            .fetch_one(&mut *tx)
            .await?;
            if !locked {
                return Ok(stale);
            }
        } else {
            sqlx::query("SET LOCAL statement_timeout = '40s'")
                .execute(&mut *tx)
                .await?;
            sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
                .bind(self.key)
                .execute(&mut *tx)
                .await?;
            sqlx::query("SET LOCAL statement_timeout = DEFAULT")
                .execute(&mut *tx)
                .await?;
        }
        if let Some((bytes, remaining)) = self.read(&mut *tx).await? {
            if !remaining.is_zero() {
                tx.commit().await?;
                return Ok(self.remember(bytes, remaining));
            }
        }
        sqlx::query("SET LOCAL statement_timeout = '30000'")
            .execute(&mut *tx)
            .await?;
        let bytes = (self.loader)(&mut tx).await?;
        sqlx::query(
            "INSERT INTO public.api_cached_snapshots (cache_key, payload, updated_at)
             VALUES ($1, $2, statement_timestamp())
             ON CONFLICT (cache_key) DO UPDATE
             SET payload = EXCLUDED.payload, updated_at = EXCLUDED.updated_at",
        )
        .bind(self.key)
        .bind(bytes.as_ref())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(self.remember(bytes, self.db_soft_ttl))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn snapshot_freshness_ends_at_the_database_ttl() {
        let ttl = Duration::from_secs(600);
        assert_eq!(snapshot_remaining(ttl, -1.0), ttl);
        assert_eq!(snapshot_remaining(ttl, 599.75), Duration::from_millis(250));
        assert_eq!(snapshot_remaining(ttl, 600.0), Duration::ZERO);
        assert_eq!(snapshot_remaining(ttl, 901.0), Duration::ZERO);
    }

    #[tokio::test]
    async fn shared_snapshot_serves_local_hits_without_waiting_for_postgres() {
        let pool = PgPool::connect_lazy("postgres://localhost/test").unwrap();
        pool.close().await;
        let cache = AppCache::new();
        let ttl = Duration::from_secs(60);
        for soft in [ttl, Duration::ZERO] {
            cache
                .core
                .insert_swr("key".into(), Bytes::from_static(b"cached"), soft, ttl);
            tokio::task::yield_now().await;
            let bytes =
                get_or_load_shared_snapshot(&pool, &cache.core, "key", ttl, ttl, ttl, |_| {
                    panic!("local hits should not run the heavy query")
                })
                .await
                .unwrap();
            assert_eq!(bytes, "cached");
        }
    }

    #[tokio::test]
    async fn singleflight_coalesces_concurrent_misses() {
        let bucket = Arc::new(CacheBucket::new(16, 1024 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..32 {
            let b = Arc::clone(&bucket);
            let c = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                b.get_or_try_load(
                    "hot",
                    Duration::from_secs(60),
                    Duration::from_secs(120),
                    move || async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        Ok::<Bytes, ()>(Bytes::from_static(b"payload"))
                    },
                )
                .await
                .unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.await.unwrap(), Bytes::from_static(b"payload"));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn singleflight_never_loses_wakeup_on_fast_leader_completion() {
        let bucket = Arc::new(CacheBucket::new(64, 1024 * 1024));
        for round in 0..100 {
            let key = format!("fast:{round}");
            let mut handles = Vec::new();
            for _ in 0..16 {
                let b = Arc::clone(&bucket);
                let k = key.clone();
                handles.push(tokio::spawn(async move {
                    b.get_or_try_load(
                        &k,
                        Duration::from_secs(60),
                        Duration::from_secs(120),
                        || async move {
                            tokio::task::yield_now().await;
                            Ok::<Bytes, ()>(Bytes::from_static(b"ok"))
                        },
                    )
                    .await
                    .unwrap()
                }));
            }
            for h in handles {
                let res = tokio::time::timeout(Duration::from_secs(2), h)
                    .await
                    .expect("waiter must never hang on lost wakeup")
                    .unwrap();
                assert_eq!(res, Bytes::from_static(b"ok"));
            }
        }
    }

    #[test]
    fn partitioned_buckets_isolate_core_from_query_flood() {
        let cache = AppCache::new();
        cache.core.insert(
            "stats.overview".into(),
            Bytes::from_static(b"core"),
            Duration::from_secs(60),
        );
        for i in 0..1400 {
            cache.queries.insert(
                format!("q:{i}"),
                Bytes::from(vec![b'x'; 1024]),
                Duration::from_secs(60),
            );
        }
        assert_eq!(
            cache.core.get("stats.overview"),
            Some(Bytes::from_static(b"core"))
        );
        assert!(cache.queries.len() <= 1024);
    }

    #[test]
    fn byte_cap_bounds_og_memory() {
        let bucket = CacheBucket::new(100, 1024);
        for i in 0..10 {
            bucket.insert(
                format!("img:{i}"),
                Bytes::from(vec![0u8; 300]),
                Duration::from_secs(60),
            );
        }
        assert!(bucket.len() <= 3);
    }
}
