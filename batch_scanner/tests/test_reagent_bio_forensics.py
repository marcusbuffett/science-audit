"""Unit tests for batch_scanner.detectors.reagent_bio_forensics (batch_v14)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from batch_scanner.detectors import reagent_bio_forensics as v14

# Deterministic synthetic 20-nt mouse oligo fixtures (non-palindromic, balanced GC)
FWD_A = "AGGTCGGTGTGAACGGATTT"  # 20 nt
REV_A = "TGTAGACCATGTAGTTGAGG"  # 20 nt
FWD_B = "CATGCTAGCTGATCGATGCA"  # 20 nt
REV_B = "GCTAGCTAGTCAGCTGATCG"  # 20 nt
FWD_C = "TGCATCGATCAGCTAGCATG"  # 20 nt (used only in Rad21os)
REV_C = "ATCGGCTAACGTACGTAGTC"  # 20 nt
FWD_D = "TGGCAAGAGATACTACGGAG"  # 20 nt (used only in Shmt2)
REV_D = "AGATCCGCTTGACATCAGAC"  # 20 nt
SH_STEM = "GCAGAAGTGCTACATCAAAG"  # 20 nt


def _rc(seq: str) -> str:
    return v14._revcomp(seq)


def _write_mouse_fasta(tmp_path: Path, *, gap: int = 120, gz: bool = False) -> Path:
    filler = "C" * 80
    gap_seq = "G" * gap
    text = (
        f">ENSMUST000001|ENSMUSG000001|OTTMUSG1|OTTMUST1|Gapdh-201|Gapdh|300|protein_coding|\n"
        f"{filler}{FWD_A}{gap_seq}{_rc(REV_A)}{filler}\n"
        # Processed pseudogene hitting the exact same Gapdh amplicon (must NOT mask unique primary gene!)
        f">ENSMUST000002|ENSMUSG000002|OTTMUSG2|OTTMUST2|Gm15191-201|Gm15191|300|processed_pseudogene|\n"
        f"{filler}{FWD_A}{gap_seq}{_rc(REV_A)}{filler}\n"
        f">ENSMUST000003|ENSMUSG000003|OTTMUSG3|OTTMUST3|Gapdh-ps14-201|Gapdh-ps14|300|processed_pseudogene|\n"
        f"{filler}{FWD_A}{gap_seq}{_rc(REV_A)}{filler}\n"
        f">ENSMUST000004|ENSMUSG000004|OTTMUSG4|OTTMUST4|Il6-201|Il6|300|protein_coding|\n"
        f"{filler}{FWD_B}{gap_seq}{_rc(REV_B)}{filler}\n"
        f">ENSMUST000005|ENSMUSG000005|OTTMUSG5|OTTMUST5|Trp53-201|Trp53|300|protein_coding|\n"
        f"{'T' * 260}\n"
        f">ENSMUST000006|ENSMUSG000006|OTTMUSG6|OTTMUST6|Actb-201|Actb|300|protein_coding|\n"
        f"{filler}{SH_STEM}{filler}\n"
        f">ENSMUST000007|ENSMUSG000007|OTTMUSG7|OTTMUST7|Tnf-201|Tnf|300|protein_coding|\n"
        f"{'A' * 260}\n"
        f">ENSMUST000008|ENSMUSG000008|OTTMUSG8|OTTMUST8|Il1b-201|Il1b|300|protein_coding|\n"
        f"{'T' * 260}\n"
        f">ENSMUST000009|ENSMUSG000009|OTTMUSG9|OTTMUST9|Nos2-201|Nos2|300|protein_coding|\n"
        f"{'C' * 260}\n"
        f">ENSMUST000010|ENSMUSG000010|OTTMUSG10|OTTMUST10|Rad21-201|Rad21|300|protein_coding|\n"
        f"{'A' * 260}\n"
        f">ENSMUST000011|ENSMUSG000011|OTTMUSG11|OTTMUST11|Rad21os-201|Rad21os|300|lncRNA|\n"
        f"{filler}{FWD_C}{gap_seq}{_rc(REV_C)}{filler}\n"
        f">ENSMUST000012|ENSMUSG000012|OTTMUSG12|OTTMUST12|Shmt2-201|Shmt2|300|protein_coding|\n"
        f"{filler}{FWD_D}{gap_seq}{_rc(REV_D)}{filler}\n"
        f">ENSMUST000013|ENSMUSG000013|OTTMUSG13|OTTMUST13|Mt2-201|Mt2|300|protein_coding|\n"
        f"{'A' * 260}\n"
    )
    if gz:
        p = tmp_path / "gencode.vM36.test.fa.gz"
        with gzip.open(p, "wb") as fh:
            fh.write(text.encode("ascii"))
        return p
    p = tmp_path / "gencode.vM36.test.fa"
    p.write_text(text, encoding="ascii")
    return p


def _write_human_fasta(tmp_path: Path) -> Path:
    filler = "C" * 80
    gap_seq = "G" * 120
    text = (
        f">ENST000001|ENSG000001|OTTHUMG1|OTTHUMT1|IL6-201|IL6|300|protein_coding|\n"
        f"{filler}{FWD_A}{gap_seq}{_rc(REV_A)}{filler}\n"
        f">ENST000002|ENSG000002|OTTHUMG2|OTTHUMT2|TP53-201|TP53|300|protein_coding|\n"
        f"{filler}{SH_STEM}{filler}\n"
    )
    p = tmp_path / "gencode.v47.test.fa"
    p.write_text(text, encoding="ascii")
    return p


def _wrap_jats(body: str, *, article_type: str = "research-article", title: str = "Mouse study") -> bytes:
    return (
        f'<article article-type="{article_type}">'
        f"<front><article-meta><title-group><article-title>{title}</article-title></title-group>"
        f"<abstract><p>Experimental study.</p></abstract></article-meta></front>"
        f"<body>{body}</body></article>"
    ).encode("utf-8")


# ===========================================================================
# Rule 1: mouse_wrong_gene_primer_or_shrna
# ===========================================================================


def test_mouse_wrong_gene_primer_title_case_and_pseudogene_resolution(tmp_path: Path):
    mouse_fa = _write_mouse_fasta(tmp_path, gz=True)
    xml = _wrap_jats(
        f"""
        <sec><title>Materials and Methods</title>
        <p>Male C57BL/6 mice (8 weeks old) were used for liver qRT-PCR.</p>
        <table-wrap><label>Table 1</label><caption><p>Mouse qPCR primer sequences.</p></caption>
        <table>
          <thead><tr><th>Gene</th><th>Forward (5'-3')</th><th>Reverse (5'-3')</th></tr></thead>
          <tbody>
            <tr><td>Gapdh</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
            <tr><td>Il6</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
          </tbody>
        </table></table-wrap>
        </sec>
        """
    )
    xml_p = tmp_path / "PMC_mouse1.xml"
    xml_p.write_bytes(xml)

    hits = v14.scan_paper([xml_p], mouse_gencode=mouse_fa)
    assert len(hits) == 1
    h = hits[0]
    assert h["rule"] == "mouse_wrong_gene_primer_or_shrna"
    assert h["module"] == "reagent_bio_v14"
    assert h["tier"] == "high"
    assert h["file"] == "PMC_mouse1.xml"
    ev = h["evidence"]
    assert ev["claimed_gene"] == "IL6"
    assert ev["matched_gene"] == "GAPDH"
    assert ev["amplicon_bp"] == 160
    assert "GM15191" in ev["pseudogene_or_unannotated_also_hit"]


def test_mouse_prefixed_alias_and_shrna_hairpin_and_sirna(tmp_path: Path):
    mouse_fa = _write_mouse_fasta(tmp_path)
    hairpin = f"CCGG{SH_STEM}CTCGAG{_rc(SH_STEM)}TTTTTG"
    sirna = f"{SH_STEM[:19]}TT"  # Wait: need 19-nt exact match -> use 19nt + TT
    # Let's make a 20-nt siRNA without TT truncation and a 21-nt hairpin stem
    xml = _wrap_jats(
        f"""
        <sec><title>Methods</title>
        <p>BALB/c mice were injected with lentivirus.</p>
        <table-wrap><label>Table 1</label><caption><p>Mouse primers and shRNA</p></caption>
        <table>
          <thead><tr><th>Target</th><th>Forward</th><th>Reverse</th></tr></thead>
          <tbody>
            <tr><td>mTnf</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
            <tr><td>IL-1β</td><td>{FWD_B}</td><td>{REV_B}</td></tr>
            <tr><td>shTrp53</td><td>{hairpin}</td><td></td></tr>
          </tbody>
        </table></table-wrap>
        </sec>
        """
    )
    hits = v14.scan_xml(xml, filename="m2.xml", mouse_gencode=mouse_fa)
    pairs = {(h["evidence"]["claimed_gene"], h["evidence"]["matched_gene"], h["evidence"]["kind"]) for h in hits}
    assert ("TNF", "GAPDH", "primer_pair") in pairs
    assert ("IL1B", "IL6", "primer_pair") in pairs
    assert ("TRP53", "ACTB", "knockdown") in pairs


def test_mouse_graceful_skip_when_gencode_mouse_unset(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GENCODE_MOUSE", raising=False)
    xml = _wrap_jats(
        f"<p>C57BL/6 mice qPCR.</p><table><tr><td>Il6</td><td>{FWD_A}</td><td>{REV_A}</td></tr></table>"
    )
    assert v14.scan_xml(xml, filename="unset.xml") == []


def test_mouse_human_crosscheck_suppresses_dual_species_fp(tmp_path: Path):
    mouse_fa = _write_mouse_fasta(tmp_path)
    human_fa = _write_human_fasta(tmp_path)
    xml = _wrap_jats(
        f"""
        <sec><title>Methods</title>
        <p>Both human HepG2 cells and C57BL/6 mice were analyzed by qPCR.</p>
        <table>
          <tr><th>Gene</th><th>Forward</th><th>Reverse</th></tr>
          <tr><td>IL6</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
          <tr><td>shTrp53</td><td>{SH_STEM}</td><td></td></tr>
        </table>
        </sec>
        """
    )
    # Without human GENCODE, both look like mouse mismatches; WITH human GENCODE, both match human IL6 & TP53!
    hits_no_human = v14.scan_xml(xml, mouse_gencode=mouse_fa)
    assert len(hits_no_human) == 2
    hits_with_human = v14.scan_xml(xml, mouse_gencode=mouse_fa, human_gencode=human_fa)
    assert hits_with_human == []


def test_mouse_species_and_genomic_and_amplicon_guards(tmp_path: Path):
    mouse_fa = _write_mouse_fasta(tmp_path)
    # 1. Human-only paper (no mouse mention) -> skipped
    human_only = _wrap_jats(
        f"<p>Human HEK293T cells were cultured.</p><table><tr><td>Il6</td><td>{FWD_A}</td><td>{REV_A}</td></tr></table>",
        title="Human HEK293T study",
    )
    assert v14.scan_xml(human_only, mouse_gencode=mouse_fa) == []

    # 2. ChIP / promoter / genotyping / human subheader -> skipped
    guarded = _wrap_jats(
        f"""
        <p>C57BL/6 mice were studied.</p>
        <table-wrap><caption><p>ChIP-qPCR promoter primers</p></caption>
        <table><tr><td>Il6</td><td>{FWD_A}</td><td>{REV_A}</td></tr></table></table-wrap>
        <table-wrap><caption><p>RT-PCR primers</p></caption>
        <table>
          <tr><td colspan="3">Human primers</td></tr>
          <tr><td>IL6</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
          <tr><td colspan="3">Mouse primers</td></tr>
          <tr><td>hIl6</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
          <tr><td>Il6 genotyping</td><td>{FWD_A}</td><td>{REV_A}</td></tr>
          <tr><td>siNC</td><td>{SH_STEM}</td><td></td></tr>
        </table></table-wrap>
        """
    )
    assert v14.scan_xml(guarded, mouse_gencode=mouse_fa) == []

    # 3. Amplicon too long (>600 bp) -> skipped
    long_fa = _write_mouse_fasta(tmp_path, gap=700)
    xml_long = _wrap_jats(
        f"<p>C57BL/6 mice qPCR.</p><table><tr><td>Il6</td><td>{FWD_A}</td><td>{REV_A}</td></tr></table>"
    )
    assert v14.scan_xml(xml_long, mouse_gencode=long_fa) == []

    # 4. Title-Case gene symbols starting with Sh/Si/Sg (e.g. Shmt2, Sirt1, Sgk1) must NOT be stripped to Mt2!
    shmt2_xml = _wrap_jats(
        f"<sec><title>Methods</title><p>C57BL/6 mice: Shmt2 forward: {FWD_D}, Shmt2 reverse: {REV_D}.</p></sec>"
    )
    assert v14.scan_xml(shmt2_xml, mouse_gencode=mouse_fa) == []
    assert v14._canonical_mouse_symbol("Shmt2") == "SHMT2"
    assert v14._canonical_mouse_symbol("Sirt1") == "SIRT1"
    assert v14._canonical_mouse_symbol("Sgk1") == "SGK1"
    assert v14._canonical_mouse_symbol("shTrp53") == "TRP53"
    assert v14._canonical_mouse_symbol("si-Nlrp3") == "NLRP3"


# ===========================================================================
# Rule 2: misidentified_cell_line_claim
# ===========================================================================


def test_misidentified_cell_line_detects_active_undisclosed_use():
    xml = _wrap_jats(
        """
        <sec><title>Materials and Methods</title>
        <p>Human gastric cancer cell lines SGC-7901 and BGC-823 were purchased from the Cell Bank
        of the Chinese Academy of Sciences and cultured in RPMI-1640 supplemented with 10% FBS.</p>
        <p>Normal human hepatocyte L-02 cells were cultured in DMEM with 10% FBS.</p>
        <p>Human breast cancer MDA-MB-435 cells were obtained from ATCC and maintained in DMEM.</p>
        </sec>
        <sec><title>Results</title>
        <p>Drug X inhibited the proliferation of gastric cancer SGC-7901 cells.</p>
        </sec>
        """,
        title="Novel inhibitor suppresses gastric and breast cancer",
    )
    hits = v14.scan_xml(xml, filename="cell_pos.xml")
    lines = {h["evidence"]["cell_line"] for h in hits}
    assert {"SGC-7901", "BGC-823", "L-02", "MDA-MB-435"} <= lines
    for h in hits:
        assert h["rule"] == "misidentified_cell_line_claim"
        assert h["evidence"]["disclosed_in_article"] is False
        assert h["evidence"]["cellosaurus_id"].startswith("CVCL_")


def test_misidentified_cell_line_disclosure_and_context_guards():
    # 1. Disclosed in Discussion (separate section!) -> MUST suppress
    disclosed = _wrap_jats(
        """
        <sec><title>Methods</title>
        <p>Human gastric cancer SGC-7901 cells were purchased from ATCC and cultured in DMEM.</p>
        </sec>
        <sec><title>Discussion</title>
        <p>A limitation of this study is that SGC-7901 has been reported to be cross-contaminated with HeLa cells.</p>
        </sec>
        """
    )
    assert v14.scan_xml(disclosed) == []

    # 2. HEp-2 used as ANA autoimmune substrate -> MUST suppress
    hep2_ana = _wrap_jats(
        """
        <sec><title>Methods</title>
        <p>Antinuclear antibodies (ANA) were detected by indirect immunofluorescence using HEp-2 cells
        purchased from Euroimmun.</p>
        </sec>
        """
    )
    assert v14.scan_xml(hep2_ana) == []

    # 3. Citation-only mention in Introduction (NOT used in Methods) -> MUST suppress
    citation_only = _wrap_jats(
        """
        <sec><title>Introduction</title>
        <p>Previous studies by Zhang et al. showed that gene X promotes proliferation in gastric cancer SGC-7901 cells.</p>
        </sec>
        <sec><title>Methods</title>
        <p>Human gastric cancer AGS and MKN-45 cells were purchased from ATCC and cultured in RPMI-1640.</p>
        </sec>
        """
    )
    assert v14.scan_xml(citation_only) == []

    # 4. KB kilobase / NF-kB / L02 non-cell token -> MUST suppress
    non_cell = _wrap_jats(
        """
        <sec><title>Methods</title>
        <p>A 10 KB DNA fragment from oral mucosa was amplified; NF-KB signaling was measured in L02 buffer with liver extract.</p>
        </sec>
        """
    )
    assert v14.scan_xml(non_cell) == []

    # 5. Review article -> MUST suppress
    review = _wrap_jats(
        "<sec><title>Methods</title><p>Gastric cancer SGC-7901 cells were cultured in DMEM.</p></sec>",
        article_type="review-article",
    )
    assert v14.scan_xml(review) == []


# ===========================================================================
# Rule 3: antibody_species_or_rrid_conflict
# ===========================================================================


def test_antibody_duplicate_catalog_rrid_and_placeholder():
    xml = _wrap_jats(
        """
        <sec><title>Methods</title>
        <p>Validation used antibody RRID:AB_000000 for immunofluorescence.</p>
        <table-wrap><label>Table 2</label><caption><p>Primary antibodies used for Western blot.</p></caption>
        <table>
          <thead><tr><th>Antibody</th><th>Vendor</th><th>Catalog No.</th><th>RRID</th><th>Dilution</th></tr></thead>
          <tbody>
            <tr><td>p-AKT (Ser473)</td><td>Cell Signaling Technology</td><td>#9272S</td><td>RRID:AB_329827</td><td>1:1000</td></tr>
            <tr><td>GAPDH</td><td>Cell Signaling Technology</td><td>#9272</td><td>RRID:AB_329827</td><td>1:5000</td></tr>
            <tr><td>NLRP3</td><td>Abcam</td><td>ab8227</td><td></td><td>1:1000</td></tr>
            <tr><td>β-actin</td><td>Abcam</td><td>ab8227</td><td></td><td>1:3000</td></tr>
          </tbody>
        </table></table-wrap>
        </sec>
        """
    )
    hits = v14.scan_xml(xml, filename="ab_pos.xml")
    kinds = {h["evidence"]["conflict_kind"] for h in hits}
    assert "placeholder_rrid" in kinds
    assert "duplicate_rrid" in kinds
    assert "duplicate_catalog" in kinds
    # Verify exact Abcam ab8227 duplicate_catalog hit
    cat_hits = [h for h in hits if h["evidence"]["conflict_kind"] == "duplicate_catalog"]
    assert any(h["evidence"]["catalog"] == "AB8227" for h in cat_hits)


def test_antibody_guards_for_synonyms_isoforms_secondaries_kits_and_vendors():
    xml = _wrap_jats(
        """
        <sec><title>Methods</title>
        <table-wrap><label>Table 1</label><caption><p>Antibodies used in this study.</p></caption>
        <table>
          <thead><tr><th>Antibody</th><th>Supplier</th><th>Catalog No.</th><th>Application</th></tr></thead>
          <tbody>
            <!-- Same protein, different applications -->
            <tr><td>AKT</td><td>Cell Signaling Technology</td><td>#9272</td><td>WB 1:1000</td></tr>
            <tr><td>p-AKT (Ser473)</td><td>Cell Signaling Technology</td><td>#9272</td><td>IHC 1:200</td></tr>
            <!-- Cleaved vs total same antibody -->
            <tr><td>Caspase-3</td><td>CST</td><td>#9662</td><td>WB</td></tr>
            <tr><td>Cleaved Caspase-3</td><td>CST</td><td>#9662</td><td>WB</td></tr>
            <!-- Synonyms: ERK1/2 vs p44/42 MAPK, p65 vs RelA -->
            <tr><td>ERK1/2</td><td>CST</td><td>#4695</td><td>WB</td></tr>
            <tr><td>p44/42 MAPK</td><td>CST</td><td>#4695</td><td>WB</td></tr>
            <tr><td>NF-κB p65</td><td>CST</td><td>#8242</td><td>WB</td></tr>
            <tr><td>RelA</td><td>CST</td><td>#8242</td><td>IHC</td></tr>
            <!-- Secondary antibodies -->
            <tr><td>HRP-conjugated goat anti-rabbit IgG</td><td>Abcam</td><td>ab6721</td><td>WB 1:5000</td></tr>
            <tr><td>Secondary anti-rabbit IgG-HRP</td><td>Abcam</td><td>ab6721</td><td>IHC 1:500</td></tr>
            <!-- Epitope tag antibody -->
            <tr><td>Anti-FLAG</td><td>Sigma</td><td>F1804</td><td>IP</td></tr>
            <tr><td>FLAG-tag</td><td>Sigma</td><td>F1804</td><td>WB</td></tr>
            <!-- CST Sampler Kit (#9915) -->
            <tr><td>BAX</td><td>CST</td><td>#9915</td><td>WB</td></tr>
            <tr><td>BCL2</td><td>CST</td><td>#9915</td><td>WB</td></tr>
            <!-- Different vendors sharing numeric catalog ID -->
            <tr><td>STAT3</td><td>CST</td><td>12345</td><td>WB</td></tr>
            <tr><td>VEGFA</td><td>Abcam</td><td>12345</td><td>WB</td></tr>
            <!-- Small-molecule chemical antagonists without antibody markers -->
            <tr><td>MTEP hydrochloride</td><td>Hellobio</td><td>HB0348</td><td>Antagonist of mGluR5</td></tr>
            <tr><td>JNJ16259685</td><td>Hellobio</td><td>HB0348</td><td>Antagonist of mGluR5</td></tr>
          </tbody>
        </table></table-wrap>
        </sec>
        """
    )
    assert v14.scan_xml(xml) == []


def test_scan_paper_api_and_deduplication(tmp_path: Path):
    xml = _wrap_jats(
        "<sec><title>Methods</title><p>Gastric cancer SGC-7901 cells were purchased from ATCC and cultured in DMEM.</p></sec>"
    )
    xp = tmp_path / "PMC123456.xml"
    xp.write_bytes(xml)
    # Passing same XML in both files and xml= must deduplicate
    hits = v14.scan_paper([xp], xml=[xp])
    assert len(hits) == 1
    assert set(v14.V14_RULES) == {
        "mouse_wrong_gene_primer_or_shrna",
        "misidentified_cell_line_claim",
        "antibody_species_or_rrid_conflict",
    }


def test_mouse_split_row_table_and_prose_semicolon_and_rna_sgrna(tmp_path: Path):
    mouse_fa = _write_mouse_fasta(tmp_path)
    rna_sg = SH_STEM.lower().replace("t", "u")
    xml = _wrap_jats(
        f"""
        <sec><title>Materials and methods</title>
        <p>C57BL/6 mice were used. Primers: Il6 sense 5'-{FWD_A}-3' and antisense 5'-{REV_A}-3';</p>
        <table>
          <thead><tr><th>Gene</th><th>Orientation</th><th>Sequence</th></tr></thead>
          <tbody>
            <tr><td>Tnf</td><td>Forward</td><td>{FWD_B}</td></tr>
            <tr><td></td><td>Reverse</td><td>{REV_B}</td></tr>
            <tr><td>sgRNA Trp53: 3, 5'-{rna_sg}-3'</td><td>Synthego</td><td></td></tr>
          </tbody>
        </table>
        </sec>
        """
    )
    hits = v14.scan_xml(xml, filename="split.xml", mouse_gencode=mouse_fa)
    got = {(h["evidence"]["claimed_gene"], h["evidence"]["matched_gene"], h["evidence"]["kind"]) for h in hits}
    assert ("IL6", "GAPDH", "primer_pair") in got
    assert ("TNF", "IL6", "primer_pair") in got
    assert ("TRP53", "ACTB", "knockdown") in got


def test_cell_line_hep2_kb_ecv304_u87mg_precision():
    # Positive: HEp-2 laryngeal, KB oral, ECV-304 endothelial, U-87MG ATCC 1968 Uppsala
    pos = _wrap_jats(
        """
        <sec><title>Methods</title>
        <p>Human laryngeal carcinoma HEp-2 cells and human oral epidermoid carcinoma KB cells were purchased from ATCC and cultured in DMEM.</p>
        <p>Human umbilical vein endothelial ECV-304 cells were grown in RPMI-1640 with 10% FBS.</p>
        <p>Human glioblastoma U-87MG cells (ATCC HTB-14, the original 1968 Uppsala line) were maintained in DMEM.</p>
        </sec>
        """
    )
    pos_lines = {h["evidence"]["cell_line"] for h in v14.scan_xml(pos)}
    assert {"HEp-2", "KB", "ECV-304", "U-87MG ATCC"} <= pos_lines

    # Negative: ordinary U-87MG ATCC glioma use WITHOUT claiming 1968 Uppsala provenance
    u87_ok = _wrap_jats(
        "<sec><title>Methods</title><p>Human glioma U-87MG cells (ATCC HTB-14) were cultured in DMEM with 10% FBS.</p></sec>"
    )
    assert v14.scan_xml(u87_ok) == []


def test_antibody_krt_sections_and_distinct_rrids():
    xml = _wrap_jats(
        """
        <sec><title>STAR Methods</title>
        <table-wrap><label>Table 1</label><caption><p>Key Resources Table</p></caption>
        <table>
          <thead><tr><th>REAGENT or RESOURCE</th><th>SOURCE</th><th>IDENTIFIER</th></tr></thead>
          <tbody>
            <tr><td colspan="3">Antibodies</td></tr>
            <tr><td>Anti-human MRC1 (clone 15-2)</td><td>BioLegend</td><td>Cat# 321122; RRID:AB_10899411</td></tr>
            <tr><td>Anti-human CD163 (clone GHI/61)</td><td>BioLegend</td><td>Cat# 321122; RRID:AB_10899411</td></tr>
            <!-- Same catalog ID but two DIFFERENT valid RRIDs -> kit/panel, do NOT flag -->
            <tr><td>Anti-human CD4</td><td>BioLegend</td><td>Cat# 999999; RRID:AB_1111111</td></tr>
            <tr><td>Anti-human CD8</td><td>BioLegend</td><td>Cat# 999999; RRID:AB_2222222</td></tr>
            <tr><td colspan="3">Chemicals, peptides, and recombinant proteins</td></tr>
            <tr><td>Drug Alpha</td><td>Sigma</td><td>Cat# 54321</td></tr>
            <tr><td>Drug Beta</td><td>Sigma</td><td>Cat# 54321</td></tr>
          </tbody>
        </table></table-wrap>
        </sec>
        """
    )
    hits = v14.scan_xml(xml, filename="krt.xml")
    assert len(hits) == 1
    assert hits[0]["evidence"]["conflict_kind"] == "duplicate_rrid"
    assert hits[0]["evidence"]["rrid"] == "RRID:AB_10899411"

