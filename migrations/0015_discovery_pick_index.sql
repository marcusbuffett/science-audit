CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_grade_s_candidates_discovery_pick
    ON grade_s_candidates (
        (corpus_source = 'springer_nature'
         OR journal LIKE 'Nat %'
         OR journal IN ('Nature', 'Science', 'Cell', 'Sci Adv', 'eLife', 'EMBO J', 'EMBO Rep', 'Cell Rep')) DESC,
        (journal = ANY('{"Nature","Nature Medicine","Nature Biotechnology","Nature Genetics","Nature Neuroscience","Nature Immunology","Nature Cell Biology","Nature Chemical Biology","Nature Methods","Nature Metabolism","Nature Cancer","Nature Aging","Nature Microbiology","Nature Biomedical Engineering","Nature Chemistry","Nature Materials","Nature Nanotechnology","Nature Synthesis","Nature Cardiovascular Research","Nature Structural & Molecular Biology","Nature Communications","Nature Plants","Nature Catalysis","Nature Water","Nature Energy","Nature Electronics","Cell","Cell Reports","Cell Metabolism","Cell Stem Cell","Cell Death & Disease","Science","Science Advances","eLife","PLOS Biology","PLoS Biol","EMBO J","EMBO Mol Med","EMBO Rep","Molecular Cell","Nucleic Acids Res","Genome Biol","PLoS Genet","PLoS Pathog","Journal of Clinical Investigation","PNAS"}'::text[]) AND journal <> 'Nucleic Acids Res') DESC,
        (COALESCE(year, 0) >= 2022) DESC,
        COALESCE(citations, 0) DESC,
        pmcid
    )
    WHERE scan_status = 'scanned_clean'
      AND NOT COALESCE(is_private, FALSE)
      AND (journal = ANY('{"Nature","Nature Medicine","Nature Biotechnology","Nature Genetics","Nature Neuroscience","Nature Immunology","Nature Cell Biology","Nature Chemical Biology","Nature Methods","Nature Metabolism","Nature Cancer","Nature Aging","Nature Microbiology","Nature Biomedical Engineering","Nature Chemistry","Nature Materials","Nature Nanotechnology","Nature Synthesis","Nature Cardiovascular Research","Nature Structural & Molecular Biology","Nature Communications","Nature Plants","Nature Catalysis","Nature Water","Nature Energy","Nature Electronics","Cell","Cell Reports","Cell Metabolism","Cell Stem Cell","Cell Death & Disease","Science","Science Advances","eLife","PLOS Biology","PLoS Biol","EMBO J","EMBO Mol Med","EMBO Rep","Molecular Cell","Nucleic Acids Res","Genome Biol","PLoS Genet","PLoS Pathog","Journal of Clinical Investigation","PNAS"}'::text[]) OR COALESCE(citations, 0) >= 100)
      AND NOT COALESCE((impact_signals->>'discovery_done')::boolean, FALSE);
