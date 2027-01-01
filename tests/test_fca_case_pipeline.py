"""Synthetic unit tests for scripts/fca_case_pipeline.py.

Uses strictly synthetic institutions, author IDs, PMIDs, DOIs, and grant fixtures.
Zero real embargoed paper identifiers or confidential case data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.fca_case_pipeline import (
    UMBRELLA_CAP_ANNUAL_USD,
    classify_us_entity,
    cluster_private_us_papers,
    compute_fca_whale_score,
    compute_realistic_damages,
    compute_topic_similarity,
    extract_senior_and_institution,
    is_private_us_entity,
    match_cluster_exclusion,
    normalize_pmcid,
    render_leaderboard_markdown,
    score_finding_scienter,
)


class TestPrivateUsEntityClassifier:
    @pytest.mark.parametrize(
        "name,country,inst_type,expected_class",
        [
            ("Harvard University", "US", "education", "private_us"),
            ("Massachusetts Institute of Technology", "US", "education", "private_us"),
            ("Stanford University", "US", "education", "private_us"),
            ("University of Pennsylvania", "US", "education", "private_us"),
            ("University of Chicago", "US", "education", "private_us"),
            ("University of Southern California", "US", "education", "private_us"),
            ("Washington University in St. Louis", "US", "education", "private_us"),
            ("George Washington University", "US", "education", "private_us"),
            ("Baylor College of Medicine", "US", "education", "private_us"),
            ("Memorial Sloan Kettering Cancer Center", "US", "healthcare", "private_us"),
            ("Dana-Farber Cancer Institute", "US", "healthcare", "private_us"),
            ("Massachusetts General Hospital", "US", "healthcare", "private_us"),
            ("Fred Hutchinson Cancer Center", "US", "nonprofit", "private_us"),
            ("Cold Spring Harbor Laboratory", "US", "nonprofit", "private_us"),
            ("Salk Institute for Biological Studies", "US", "nonprofit", "private_us"),
            ("Broad Institute", "US", "nonprofit", "private_us"),
            ("St. Jude Children's Research Hospital", "US", "healthcare", "private_us"),
            ("Synthetic BioTherapeutics LLC", "US", "company", "private_us"),
            # Public state universities (11th Amendment sovereign immunity -> excluded)
            ("University of California, Los Angeles", "US", "education", "public_state_excluded"),
            ("University of California, San Francisco", "US", "education", "public_state_excluded"),
            ("University of Michigan–Ann Arbor", "US", "education", "public_state_excluded"),
            ("University of Texas Southwestern Medical Center", "US", "healthcare", "public_state_excluded"),
            ("The University of Texas MD Anderson Cancer Center", "US", "healthcare", "public_state_excluded"),
            ("University of Washington", "US", "education", "public_state_excluded"),
            ("University of North Carolina at Chapel Hill", "US", "education", "public_state_excluded"),
            ("University of Wisconsin–Madison", "US", "education", "public_state_excluded"),
            ("Ohio State University", "US", "education", "public_state_excluded"),
            ("Pennsylvania State University", "US", "education", "public_state_excluded"),
            ("University of Colorado Anschutz Medical Campus", "US", "education", "public_state_excluded"),
            ("Georgia Institute of Technology", "US", "education", "public_state_excluded"),
            ("Rutgers, The State University of New Jersey", "US", "education", "public_state_excluded"),
            ("Stony Brook University", "US", "education", "public_state_excluded"),
            # Federal / NIH intramural (cannot sue US govt under FCA -> excluded)
            ("National Cancer Institute", "US", "government", "federal_excluded"),
            ("National Institutes of Health", "US", "government", "federal_excluded"),
            ("Veterans Affairs Palo Alto Health Care System", "US", "healthcare", "federal_excluded"),
            ("VA Western New York Healthcare System", "US", "healthcare", "federal_excluded"),
            ("Lawrence Berkeley National Laboratory", "US", "facility", "federal_excluded"),
            # Non-US -> excluded
            ("University of Oxford", "GB", "education", "non_us_excluded"),
            ("Harvard Medical School", "CN", "education", "non_us_excluded"),
        ],
    )
    def test_entity_classification(self, name, country, inst_type, expected_class):
        cls, _, _ = classify_us_entity(name, country, inst_type)
        assert cls == expected_class
        assert is_private_us_entity(name, country, inst_type) == (expected_class == "private_us")

    def test_hhmi_does_not_shadow_public_state_host(self):
        work = {
            "authorships": [
                {
                    "author_position": "last",
                    "is_corresponding": True,
                    "author": {"id": "https://openalex.org/A100", "display_name": "Jane Synthetic", "orcid": ""},
                    "institutions": [
                        {
                            "id": "https://openalex.org/I_HHMI",
                            "display_name": "Howard Hughes Medical Institute",
                            "country_code": "US",
                            "type": "nonprofit",
                        },
                        {
                            "id": "https://openalex.org/I_UCB",
                            "display_name": "University of California, Berkeley",
                            "country_code": "US",
                            "type": "education",
                        },
                    ],
                }
            ]
        }
        info = extract_senior_and_institution(work)
        assert info["institution_name"] == "University of California, Berkeley"
        assert info["entity_class"] == "public_state_excluded"
        assert info["has_hhmi"] is True


class TestRealisticDamagesEngine:
    def _sample_papers(self):
        return [
            {
                "pmcid": "PMC9000001",
                "pmid": "90000001",
                "pmcid_live_date": "2021-06-15",
                "publication_date": "2021-06-01",
                "year": 2021,
                "title": "Ferroptosis lipid peroxidation drives glioblastoma resistance to radiotherapy",
                "abstract": "We demonstrate that GPX4 inhibition triggers ferroptosis and lipid peroxidation in glioblastoma xenografts.",
                "concepts": ["Ferroptosis", "Glioblastoma", "Lipid peroxidation", "GPX4"],
                "topics": ["Cancer biology"],
                "official_core_projects": ["R01CA990001", "P30CA990099", "U54CA990055"],
            }
        ]

    def test_tier1_tier2_tier3_umbrella_cap_and_core_exclusion(self):
        papers = self._sample_papers()
        pi_ids = {555001}
        pi_names = ["Alice Example"]
        projects = [
            # Pre-PMCID Type 5 on linked R01 -> MUST NOT COUNT
            {
                "appl_id": 1,
                "project_num": "5R01CA990001-02",
                "core_project_num": "R01CA990001",
                "activity_code": "R01",
                "award_type": "5",
                "fiscal_year": 2021,
                "award_amount": 600_000,
                "award_notice_date": "2021-05-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Ferroptosis in glioblastoma",
                "abstract_text": "GPX4 lipid peroxidation radiotherapy",
            },
            # Post-PMCID Type 5 on linked R01 -> TIER 1 (100%, in SOL)
            {
                "appl_id": 2,
                "project_num": "5R01CA990001-03",
                "core_project_num": "R01CA990001",
                "activity_code": "R01",
                "award_type": "5",
                "fiscal_year": 2022,
                "award_amount": 700_000,
                "award_notice_date": "2022-05-15",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Ferroptosis in glioblastoma",
                "abstract_text": "GPX4 lipid peroxidation radiotherapy",
            },
            # Post-PMCID Type 2 competing renewal on linked R01 -> TIER 1 (100%, in SOL)
            {
                "appl_id": 3,
                "project_num": "2R01CA990001-06",
                "core_project_num": "R01CA990001",
                "activity_code": "R01",
                "award_type": "2",
                "fiscal_year": 2024,
                "award_amount": 800_000,
                "award_notice_date": "2024-06-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Ferroptosis in glioblastoma renewal",
                "abstract_text": "GPX4 lipid peroxidation radiotherapy",
            },
            # Linked institutional P30 Cancer Center Core where Alice is NOT PI -> EXCLUDED
            {
                "appl_id": 4,
                "project_num": "5P30CA990099-12",
                "core_project_num": "P30CA990099",
                "activity_code": "P30",
                "award_type": "5",
                "fiscal_year": 2023,
                "award_amount": 14_000_000,
                "award_notice_date": "2023-07-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 999999, "full_name": "DIRECTOR SOMEONE"}],
                "project_title": "Cancer Center Support Grant",
                "abstract_text": "Core infrastructure",
            },
            # Linked U54 umbrella where Alice IS PI ($12M) -> CAPPED AT $5M/yr
            {
                "appl_id": 5,
                "project_num": "5U54CA990055-04",
                "core_project_num": "U54CA990055",
                "activity_code": "U54",
                "award_type": "5",
                "fiscal_year": 2023,
                "award_amount": 12_000_000,
                "award_notice_date": "2023-08-01",
                "subproject_id": None,
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Glioblastoma Ferroptosis Consortium",
                "abstract_text": "Ferroptosis GPX4 glioblastoma",
            },
            # Post-PMCID Type 1 same-topic follow-on R01 + Type 5 continuation -> TIER 2 (50%)
            {
                "appl_id": 6,
                "project_num": "1R01CA880002-01",
                "core_project_num": "R01CA880002",
                "activity_code": "R01",
                "award_type": "1",
                "fiscal_year": 2023,
                "award_amount": 1_000_000,
                "award_notice_date": "2023-03-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Targeting GPX4 lipid peroxidation and ferroptosis in glioblastoma",
                "abstract_text": "In glioblastoma xenografts, ferroptosis and lipid peroxidation overcome radiotherapy resistance.",
            },
            {
                "appl_id": 7,
                "project_num": "5R01CA880002-02",
                "core_project_num": "R01CA880002",
                "activity_code": "R01",
                "award_type": "5",
                "fiscal_year": 2024,
                "award_amount": 1_000_000,
                "award_notice_date": "2024-03-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Targeting GPX4 lipid peroxidation and ferroptosis in glioblastoma",
                "abstract_text": "In glioblastoma xenografts, ferroptosis and lipid peroxidation overcome radiotherapy resistance.",
            },
            # Unrelated topic Type 1 -> TIER 3 (0% weight)
            {
                "appl_id": 8,
                "project_num": "1R01EY770003-01",
                "core_project_num": "R01EY770003",
                "activity_code": "R01",
                "award_type": "1",
                "fiscal_year": 2024,
                "award_amount": 900_000,
                "award_notice_date": "2024-04-01",
                "org_name": "SYNTHETIC PRIVATE UNIVERSITY",
                "principal_investigators": [{"profile_id": 555001, "full_name": "ALICE EXAMPLE"}],
                "project_title": "Retinal photoreceptor synapse optics in zebrafish",
                "abstract_text": "Bipolar retinal synapses mediate phototransduction in larval zebrafish eyes.",
            },
        ]

        res = compute_realistic_damages(
            cluster_papers=papers,
            projects=projects,
            pi_profile_ids=pi_ids,
            pi_names=pi_names,
            cluster_institution="Synthetic Private University",
        )
        # Tier 1 = 700k + 800k + 5M (capped U54) = 6.5M; P30 excluded; pre-PMCID excluded
        assert res["tier1_usd"] == 700_000 + 800_000 + UMBRELLA_CAP_ANNUAL_USD
        assert res["umbrella_capped"] is True
        assert res["excluded_core_award_count"] == 1
        # Tier 2 raw = 1M + 1M = 2M -> weighted = 1M
        assert res["tier2_raw_usd"] == 2_000_000
        assert res["tier2_weighted_usd"] == 1_000_000
        # Tier 3 = 900k (0% weight)
        assert res["tier3_usd"] == 900_000
        assert res["realistic_single_usd"] == 7_500_000
        assert res["realistic_treble_usd"] == 22_500_000
        assert res["has_active_post2021_sol"] is True

    def test_parent_subproject_no_double_counting_and_coauthor_exclusion(self):
        papers = [
            {
                "pmcid": "PMC9000010",
                "pmid": "90000010",
                "pmcid_live_date": "2021-03-01",
                "year": 2021,
                "title": "Bone remodeling pathways",
                "abstract": "Osteoblast remodeling",
                "paper_scienter_score": 88,
                "official_core_projects": ["P01AG990001", "R01AG990002"],
            }
        ]
        projects = [
            # Parent P01 row ($1.8M) + two subprojects ($0.4M, $0.5M) for same FY -> count parent ONLY!
            {
                "appl_id": 101,
                "project_num": "5P01AG990001-02",
                "core_project_num": "P01AG990001",
                "activity_code": "P01",
                "award_type": "5",
                "fiscal_year": 2022,
                "award_amount": 1_800_000,
                "award_notice_date": "2022-02-01",
                "subproject_id": None,
                "org_name": "Johns Hopkins University",
                "principal_investigators": [{"profile_id": 777, "full_name": "BOB SYNTHETIC"}],
            },
            {
                "appl_id": 102,
                "project_num": "5P01AG990001-02",
                "core_project_num": "P01AG990001",
                "activity_code": "P01",
                "award_type": "5",
                "fiscal_year": 2022,
                "award_amount": 400_000,
                "award_notice_date": "2022-02-01",
                "subproject_id": "5559",
                "org_name": "Johns Hopkins University",
                "principal_investigators": [{"profile_id": 777, "full_name": "BOB SYNTHETIC"}],
            },
            {
                "appl_id": 103,
                "project_num": "5P01AG990001-02",
                "core_project_num": "P01AG990001",
                "activity_code": "P01",
                "award_type": "5",
                "fiscal_year": 2022,
                "award_amount": 500_000,
                "award_notice_date": "2022-02-01",
                "subproject_id": "5560",
                "org_name": "Johns Hopkins University",
                "principal_investigators": [{"profile_id": 888, "full_name": "COAUTHOR OTHER"}],
            },
            # Collaborator-only R01 (NOT Bob Synthetic's grant) -> tracked in coauthor_tier1_usd, NOT tier1_usd!
            {
                "appl_id": 104,
                "project_num": "5R01AG990002-04",
                "core_project_num": "R01AG990002",
                "activity_code": "R01",
                "award_type": "5",
                "fiscal_year": 2023,
                "award_amount": 2_500_000,
                "award_notice_date": "2023-05-01",
                "subproject_id": None,
                "org_name": "Johns Hopkins University",
                "principal_investigators": [{"profile_id": 999, "full_name": "OTHER LAB PI"}],
            },
        ]
        res = compute_realistic_damages(
            cluster_papers=papers,
            projects=projects,
            pi_profile_ids={777},
            pi_names=["Bob Synthetic"],
            cluster_institution="Johns Hopkins University",
        )
        assert res["tier1_usd"] == 1_800_000
        assert res["coauthor_tier1_usd"] == 2_500_000
        assert res["realistic_single_usd"] == 1_800_000

    def test_topic_similarity_separates_matching_vs_unrelated(self):
        paper_txt = "Ferroptosis GPX4 lipid peroxidation glioblastoma radiotherapy xenograft"
        same_txt = "Targeting GPX4 lipid peroxidation and ferroptosis in glioblastoma xenografts"
        other_txt = "Photoreceptor retinal ganglion synapse optics in larval zebrafish"
        assert compute_topic_similarity(paper_txt, same_txt) >= 0.30
        assert compute_topic_similarity(paper_txt, other_txt) < 0.05


class TestScienterClusteringExclusionsAndRanking:
    def test_scienter_tiers_rank_fabrication_above_typos(self):
        s_prng, t_prng, _ = score_finding_scienter(
            {
                "category_canonical": "synthetic_or_prng_data",
                "effective_severity": "critical",
                "conclusion_impact": "changes_or_invalidates_outcome",
                "scanner_name": "batch_v16/prng_deep_stream",
            }
        )
        s_rand, t_rand, _ = score_finding_scienter(
            {
                "category_canonical": "synthetic_or_prng_data",
                "effective_severity": "high",
                "scanner_name": "batch_v8/volatile_rand_formula",
            }
        )
        s_img, t_img, _ = score_finding_scienter(
            {
                "category_canonical": "unexplained_image_duplication",
                "effective_severity": "high",
                "scanner_name": "batch_v3/sift_overlap",
                "title": "Rotated and cropped microscopy panel reused across treatment conditions",
            }
        )
        s_typo, t_typo, _ = score_finding_scienter(
            {
                "category_canonical": "miscalculation_or_reporting",
                "effective_severity": "high",
                "scanner_name": "batch_v4/statcheck_p",
            }
        )
        assert t_prng == "S" and s_prng >= 95
        assert t_rand == "S" and s_rand >= 95
        assert t_img == "A" and 75 <= s_img <= 92
        assert t_typo == "C" and 15 <= s_typo <= 30

    def test_multi_paper_and_same_institution_coauthor_clustering(self):
        papers = [
            {
                "pmcid": "PMC1001",
                "entity_class": "private_us",
                "entity_subtype": "private_university",
                "institution_id": "https://openalex.org/I_PRIV1",
                "institution_name": "Harvard University",
                "senior_pi_id": "https://openalex.org/A_PI1",
                "senior_pi_name": "Elena Synthetic",
                "corresponding_pis": [{"id": "https://openalex.org/A_PI1", "name": "Elena Synthetic"}],
                "all_authors": [
                    {"id": "https://openalex.org/A_POSTDOC", "name": "Sam Postdoc"},
                    {"id": "https://openalex.org/A_PI1", "name": "Elena Synthetic"},
                ],
                "paper_scienter_score": 96,
                "findings": [{"finding_id": 1}],
            },
            # Second paper at same institution where Elena is co-author & Sam is senior
            {
                "pmcid": "PMC1002",
                "entity_class": "private_us",
                "entity_subtype": "private_university",
                "institution_id": "https://openalex.org/I_PRIV1",
                "institution_name": "Harvard University",
                "senior_pi_id": "https://openalex.org/A_POSTDOC",
                "senior_pi_name": "Sam Postdoc",
                "corresponding_pis": [{"id": "https://openalex.org/A_POSTDOC", "name": "Sam Postdoc"}],
                "all_authors": [
                    {"id": "https://openalex.org/A_PI1", "name": "Elena Synthetic"},
                    {"id": "https://openalex.org/A_POSTDOC", "name": "Sam Postdoc"},
                ],
                "paper_scienter_score": 88,
                "findings": [{"finding_id": 2}],
            },
            # Paper by same-named author at DIFFERENT institution -> stays separate!
            {
                "pmcid": "PMC1003",
                "entity_class": "private_us",
                "entity_subtype": "private_university",
                "institution_id": "https://openalex.org/I_PRIV2",
                "institution_name": "Stanford University",
                "senior_pi_id": "https://openalex.org/A_OTHER",
                "senior_pi_name": "Elena Synthetic",
                "corresponding_pis": [],
                "all_authors": [{"id": "https://openalex.org/A_OTHER", "name": "Elena Synthetic"}],
                "paper_scienter_score": 85,
                "findings": [{"finding_id": 3}],
            },
        ]
        clusters = cluster_private_us_papers(papers)
        assert len(clusters) == 2
        counts = sorted(c["paper_count"] for c in clusters)
        assert counts == [1, 2]

    def test_exclusion_tagging_and_conflict_matching(self):
        exclusions = [
            {
                "status": "CONFLICT_COUNSEL",
                "institution_wide": True,
                "institutions": ["Synthetic Conflict University"],
                "notes": "Firm-wide conflict",
            },
            {
                "status": "PITCHED_OTHER",
                "pi_names": ["Marcus Placeholder"],
                "pmcids": ["PMC7777777"],
                "institutions": ["Harvard University"],
                "notes": "Previously pitched",
            },
        ]
        c_conflict = {
            "institution_name": "Synthetic Conflict University",
            "pi_names": ["Unrelated PI"],
            "papers": [{"pmcid": "PMC8888888", "doi": "10.1000/test1"}],
        }
        c_pitched = {
            "institution_name": "Harvard University",
            "pi_names": ["Marcus Placeholder"],
            "papers": [{"pmcid": "PMC7777777", "doi": "10.1000/test2"}],
        }
        c_clean = {
            "institution_name": "Stanford University",
            "pi_names": ["Clean Candidate"],
            "papers": [{"pmcid": "PMC9999999", "doi": "10.1000/test3"}],
        }
        assert match_cluster_exclusion(c_conflict, exclusions)[0] == "CONFLICT_COUNSEL"
        assert match_cluster_exclusion(c_pitched, exclusions)[0] == "PITCHED_OTHER"
        assert match_cluster_exclusion(c_clean, exclusions)[0] == "AVAILABLE"

    def test_whale_score_prioritizes_multilabs_scienter_and_damps_umbrellas(self):
        # 2-paper Tier A lab ($5M) beats 1-paper Tier A lab ($5M)
        two_paper = compute_fca_whale_score(2, 88, 5_000_000, 5_000_000, 0.30, True)
        one_paper = compute_fca_whale_score(1, 88, 5_000_000, 5_000_000, 0.30, True)
        assert two_paper > 2.4 * one_paper

        # Tier S fabrication ($8M) crushes Tier C typo ($25M)
        tier_s = compute_fca_whale_score(1, 98, 8_000_000, 8_000_000, 0.25, True)
        tier_c = compute_fca_whale_score(1, 22, 25_000_000, 25_000_000, 0.25, True)
        assert tier_s > 10.0 * tier_c

        # Clean bar dominates tainted PubPeer bar
        clean = compute_fca_whale_score(1, 95, 6_000_000, 6_000_000, 0.20, True)
        tainted = compute_fca_whale_score(1, 95, 6_000_000, 6_000_000, 0.20, False)
        assert clean == pytest.approx(5.0 * tainted, rel=0.02)

        # Heavy penalty below $1M
        small = compute_fca_whale_score(1, 95, 300_000, 300_000, 0.20, True)
        mid = compute_fca_whale_score(1, 95, 5_000_000, 5_000_000, 0.20, True)
        assert mid > 10.0 * small

        # Log-damped above $20M: $200M is NOT 10x larger than $10M
        ten_m = compute_fca_whale_score(1, 95, 10_000_000, 10_000_000, 0.20, True)
        mega = compute_fca_whale_score(1, 95, 200_000_000, 200_000_000, 0.20, True)
        assert mega < 1.6 * ten_m

    def test_markdown_report_separates_available_and_excluded(self):
        payload = {
            "generated_at": "2027-01-01T00:00:00+00:00",
            "vault_summary": {
                "total_findings": 2,
                "distinct_papers": 2,
                "openalex_resolved": 2,
                "entity_counts": {"private_us": 2},
                "private_cluster_count": 2,
                "multi_paper_private_clusters": 0,
                "available_clusters": 1,
                "available_clean_clusters": 1,
            },
            "clusters": [
                {
                    "cluster_id": "aaa111",
                    "primary_pi_name": "Clean PI",
                    "institution_name": "Synthetic Private Univ",
                    "paper_count": 1,
                    "max_scienter_score": 98,
                    "scienter_tier": "S",
                    "proof_summary": "PRNG synthetic data",
                    "whale_score": 300.0,
                    "clean_bar": True,
                    "pubpeer_total_comments": 0,
                    "notice_flags": "none",
                    "grant_citation_share": 0.42,
                    "exclusion_status": "AVAILABLE",
                    "exclusion_notes": "",
                    "damages": {
                        "tier1_usd": 4_000_000,
                        "tier2_raw_usd": 1_000_000,
                        "tier2_weighted_usd": 500_000,
                        "realistic_single_usd": 4_500_000,
                        "realistic_treble_usd": 13_500_000,
                        "sol_realistic_single_usd": 4_500_000,
                        "treble_range_usd": [12_000_000, 13_500_000],
                        "tier1_core_grants": ["R01CA000001"],
                        "tier2_core_grants": ["R01CA000002"],
                        "umbrella_capped": False,
                    },
                    "papers": [
                        {
                            "pmcid": "PMC9000001",
                            "pmid": "90000001",
                            "doi": "10.1000/synthetic1",
                            "pmcid_live_date": "2022-01-10",
                            "citations": 50,
                            "paper_scienter_score": 98,
                            "proof_summary": "PRNG synthetic data",
                            "official_core_projects": ["R01CA000001"],
                        }
                    ],
                },
                {
                    "cluster_id": "bbb222",
                    "primary_pi_name": "Conflicted PI",
                    "institution_name": "Conflicted Private Univ",
                    "paper_count": 1,
                    "max_scienter_score": 95,
                    "scienter_tier": "S",
                    "proof_summary": "Offset splice",
                    "whale_score": 250.0,
                    "clean_bar": True,
                    "pubpeer_total_comments": 0,
                    "notice_flags": "none",
                    "grant_citation_share": 0.25,
                    "exclusion_status": "CONFLICT_COUNSEL",
                    "exclusion_notes": "Conflict",
                    "damages": {
                        "tier1_usd": 3_000_000,
                        "tier2_raw_usd": 0,
                        "tier2_weighted_usd": 0,
                        "realistic_single_usd": 3_000_000,
                        "realistic_treble_usd": 9_000_000,
                        "sol_realistic_single_usd": 3_000_000,
                        "treble_range_usd": [9_000_000, 9_000_000],
                        "tier1_core_grants": [],
                        "tier2_core_grants": [],
                        "umbrella_capped": False,
                    },
                    "papers": [],
                },
            ],
        }
        md = render_leaderboard_markdown(payload, top_n=10)
        assert "Clean PI" in md
        assert "Previously Pitched / Conflicted" in md
        assert "CONFLICT_COUNSEL" in md

    def test_normalize_pmcid_handles_openalex_urls(self):
        assert normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/13522480") == "PMC13522480"
        assert normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9876543/") == "PMC9876543"
        assert normalize_pmcid("pmc123456") == "PMC123456"
