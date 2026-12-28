CREATE TABLE IF NOT EXISTS public.api_cached_snapshots (
    cache_key TEXT PRIMARY KEY,
    payload BYTEA NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
