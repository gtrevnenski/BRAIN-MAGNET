"""Reconcile Lee, Guo and Koornstra source records for hg38 reference CB scoring."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from difflib import SequenceMatcher
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen
from zipfile import ZipFile

from openpyxl import load_workbook
from pyfaidx import Fasta

from brain_magnet.inference import SEQ_LEN, centered_variant_region

DATASETS = ("lee", "guo", "koornstra")
EXPECTED = {
    "lee": {"emVar": 683, "MPRA-nonallelic": 6396},
    "guo": {"daSNV": 892, "non-daSNV": 1329},
    "koornstra": {"emVar": 7002, "non-emVar": 7002},
}
PRIMARY = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY", "chrM"}
BASES = set("ACGT")
COMPLEMENT = str.maketrans("ACGT", "TGCA")
CONTROL_SEED = 42
MANIFEST_FIELDS = (
    "record_id", "dataset", "variant_id", "label", "assembly", "chrom", "pos", "ref", "alt",
    "source_chrom", "source_pos_hg19", "source_ref", "source_alt", "lift_strand",
    "source", "source_row", "control_sample_rank", "source_metadata",
    "region_start", "region_end", "target_offset", "sequence_sha256", "status", "variant_qc", "error",
)


def write_tsv(path, fields, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def xlsx_rows(workbook, sheet):
    rows = workbook[sheet].values
    header = next(rows)
    for line, values in enumerate(rows, 2):
        yield line, dict(zip(header, values))


def source_variant(dataset, source, line, identifier, label, **fields):
    return dict(
        dataset=dataset, source=source, source_row=line, variant_id=identifier, label=label,
        variant_qc=[], **fields,
    )


def coordinate(text):
    number = Decimal(text)
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Expected an integer genomic coordinate, got {text!r}")
    return int(number)


def upload_alleles(folder, stem, audit):
    bed, vcf = (folder / f"{stem}_hg38.{ext}" for ext in ("bed", "vcf"))
    positions, variants = Counter(), defaultdict(list)
    with bed.open() as handle:
        for line in handle:
            if line.strip() and not line.startswith(("#", "track ", "browser ")):
                chrom, start, end = line.split()[:3]
                if coordinate(start) + 1 != coordinate(end):
                    raise ValueError(f"{bed}: expected a single-base BED interval: {line.rstrip()}")
                positions[chrom, coordinate(end)] += 1
    with vcf.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip() and not line.startswith("#"):
                chrom, pos, identifier, ref, alt = line.split()[:5]
                variants[chrom, coordinate(pos)].append((identifier, ref, alt, line_no))
    audit.update(
        uploaded_bed_rows=sum(positions.values()),
        uploaded_vcf_rows=sum(map(len, variants.values())),
        uploaded_bed_vcf_position_conflicts=sorted(positions.keys() ^ variants.keys()),
        uploaded_duplicate_bed_positions=[key for key, n in positions.items() if n > 1],
        uploaded_duplicate_vcf_alleles=[
            (*key, *row) for key, rows in variants.items()
            for row, n in Counter(record[:3] for record in rows).items() if n > 1
        ],
        uploaded_multiallelic_positions=[key for key, rows in variants.items() if len(rows) > 1],
    )
    return variants


def lee_records(folder, audit):
    variants = upload_alleles(folder, "emVar_Lee", audit)
    filename = "Lee-S1B_table.xlsx"
    workbook = load_workbook(folder / filename, read_only=True, data_only=True)
    observed = set()
    for line, row in xlsx_rows(workbook, "Table S1B"):
        label = row["Variant_Class"]
        if label not in EXPECTED["lee"]:
            continue
        key = row["CHR"], int(row["BP_HG38"])
        identifier = row["RSID"]
        pair = {row["A1"], row["A2"]}
        matches = [(r, a, n) for i, r, a, n in variants.get(key, ()) if i == identifier and {r, a} == pair]
        record = source_variant(
            "lee", f"{filename}#Table S1B", line, identifier, label,
            chrom=key[0], pos=key[1], source_chrom=key[0], source_pos_hg19=row["BP_HG19"],
            source_metadata={k: row[k] for k in ("iSNP", "MPRA_FDR", "MPRA_logFC", "A1", "A2")},
        )
        if len(matches) == 1:
            ref, alt, vcf_line = matches[0]
            record.update(ref=ref, alt=alt, source_ref=ref, source_alt=alt, lift_strand="+")
            record["source_metadata"]["vcf_line"] = vcf_line
            observed.add((*key, identifier, vcf_line))
        else:
            record["error"] = f"expected one uploaded VCF row matching position, ID and alleles; found {len(matches)}"
        yield record
    workbook.close()
    audit["unmatched_uploaded_vcf"] = [
        (*key, identifier, line) for key, rows in variants.items() for identifier, _, _, line in rows
        if (*key, identifier, line) not in observed
    ]


def guo_records(folder, audit):
    uploaded = upload_alleles(folder, "daSNVs", audit)
    rank = {}
    with (folder / "SNP_percentile.all_rank.csv").open(newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            if row["group"] != "daSNVs":
                continue
            chrom, interval = row["hg19"].split(":")
            start, end = map(int, interval.split("-"))
            key = chrom, start
            if start != end or key in rank:
                raise ValueError(f"Guo label CSV line {line}: unexpected one-base ID or duplicate {key}")
            rank[key] = (row["chr_hg38"], int(row["pos_hg38"]), row["positive"], line)

    filename = "41588_2023_1533_MOESM6_ESM.xlsx"
    workbook = load_workbook(folder / filename, read_only=True, data_only=True)
    positives = {}
    for line, row in xlsx_rows(workbook, "Data_S5_mpra_results_annotated"):
        key = row["Chr"], int(row["Position"])
        if key in positives:
            raise ValueError(f"Duplicate Guo Supplementary Data 3 positive {key}")
        positives[key] = line, row
    oligos = defaultdict(lambda: {"Ref": set(), "all_alt": set()})
    first_line = {}
    for line, row in xlsx_rows(workbook, "oligo_sequences"):
        chrom, pos, kind, base, _ = row["id"].split(".")
        key = chrom, int(pos)
        oligos[key][kind].add(base)
        first_line.setdefault(key, line)
    workbook.close()

    unmatched_positives = positives.keys() - oligos.keys()
    label_conflicts = [key for key, entry in rank.items() if (entry[2] == "yes") != (key in positives)]
    if unmatched_positives or label_conflicts:
        raise ValueError(f"Guo source conflicts: absent positives {unmatched_positives}, label conflicts {label_conflicts}")
    audit.update(
        supplement_oligo_loci=len(oligos), supplement_positive_loci=len(positives),
        uploaded_labeled_loci=len(rank), uploaded_label_missing_loci=len(oligos.keys() - rank.keys()),
        uploaded_labeled_loci_without_vcf=sum(entry[:2] not in uploaded for entry in rank.values()),
    )
    for key, alleles in oligos.items():
        chrom, pos = key
        metadata = {k: sorted(v) for k, v in alleles.items()}
        if key in rank:
            hg38_chrom, hg38_pos, _, line = rank[key]
            metadata.update(label_csv_line=line, uploaded_hg38=f"{hg38_chrom}:{hg38_pos}")
        if key in positives:
            line, row = positives[key]
            alt = row["Ref/Alt"]
            ref, alt = alt.split()[0].split("/")
            metadata.update({k: row[k] for k in ("Ref/Alt", "Index_SNP", "mpra_pval_mean", "mpra_logfc_mean")})
            sheet = "Data_S5_mpra_results_annotated"
            label, identifier = "daSNV", row["Linked_SNP"]
        else:
            line = first_line[key]
            ref, alt = (",".join(sorted(alleles[k])) for k in ("Ref", "all_alt"))
            sheet = "oligo_sequences"
            label, identifier = "non-daSNV", f"{chrom}:{pos}"
        yield source_variant(
            "guo", f"{filename}#{sheet}", line, identifier, label,
            source_chrom=chrom, source_pos_hg19=pos, source_ref=ref, source_alt=alt,
            source_metadata=metadata,
        )
    labeled_hg38 = {entry[:2] for entry in rank.values()}
    audit["uploaded_vcf_rows_without_label"] = [
        (*key, row[-1]) for key, rows in uploaded.items() for row in rows
        if key not in labeled_hg38
    ]


def koornstra_tables(folder, audit):
    filename = "hNSC.zip"
    members = {
        label: f"hNSC/hnsc_no_downsampling_snp-permutation_freeze7_{kind}_04042024_ANNOTATED.txt"
        for label, kind in (("emVar", "wilc-emvars"), ("non-emVar", "controls"))
    }
    records, sampled = [], []

    def as_record(label, line, row, rank=None):
        metadata = {k: v for k, v in row.items() if k.startswith("hNPC.") or k.endswith("element.count")}
        return source_variant(
            "koornstra", f"{filename}#{members[label]}", line, row["SNP_ID"], label,
            source_chrom="chr" + row["chrom"].removeprefix("chr"), source_pos_hg19=int(row["pos.hg19"]),
            source_ref=row["ref.seq"], source_alt=row["alt.seq"], source_metadata=metadata,
            control_sample_rank=rank,
        )

    with ZipFile(folder / filename) as archive:
        with io.TextIOWrapper(archive.open(members["emVar"])) as handle:
            positives = csv.DictReader(handle, delimiter="\t")
            records.extend(as_record("emVar", line, row) for line, row in enumerate(positives, 2))
        positive_ids = {row["variant_id"] for row in records}
        with io.TextIOWrapper(archive.open(members["non-emVar"])) as handle:
            header = next(handle).split("\t")
            if header[0] != "SNP_ID":
                raise ValueError("Expected SNP_ID as first column in the hNSC control pool")
            counts, eligible_lines = Counter(), []
            for line, text in enumerate(handle, 2):
                identifier = text.split("\t", 1)[0]
                counts[identifier] += 1
                if identifier not in positive_ids:
                    eligible_lines.append(line)
        if any(n > 1 for n in counts.values()):
            raise ValueError("Duplicate SNP_IDs in the hNSC control pool")
        ranks = {line: rank for rank, line in enumerate(
            random.Random(CONTROL_SEED).sample(eligible_lines, EXPECTED["koornstra"]["non-emVar"]), 1
        )}
        with io.TextIOWrapper(archive.open(members["non-emVar"])) as handle:
            controls = csv.DictReader(handle, delimiter="\t")
            sampled = [as_record("non-emVar", line, row, ranks[line])
                       for line, row in enumerate(controls, 2) if line in ranks]
    audit.update(control_pool_rows=len(counts), control_pool_eligible=len(eligible_lines),
                 control_positive_id_overlap=sorted(positive_ids & counts.keys()), control_seed=CONTROL_SEED)
    return records + sorted(sampled, key=lambda row: row["control_sample_rank"])


def lift_points(chain_file, sites, contigs):
    """Map only the requested hg19 bases through ungapped UCSC chain blocks."""
    by_chrom = defaultdict(set)
    for chrom, pos in sites:
        by_chrom[chrom].add(pos - 1)
    points = {chrom: sorted(positions) for chrom, positions in by_chrom.items()}
    mapping = defaultdict(set)
    with gzip.open(chain_file, "rt") as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "chain":
                chrom, src_strand, start = fields[2], fields[4], int(fields[5])
                dest, size, strand, offset = fields[7], int(fields[8]), fields[9], int(fields[10])
                if src_strand != "+":
                    raise ValueError(f"Unexpected source chain strand for {chrom}")
                positions = points.get(chrom, []) if dest in contigs else []
                continue
            length = int(fields[0])
            first = bisect_left(positions, start)
            last = bisect_left(positions, start + length)
            for point in positions[first:last]:
                target = offset + point - start
                target_pos = target + 1 if strand == "+" else size - target
                mapping[chrom, point + 1].add((dest, target_pos, strand))
            if len(fields) == 3:
                start += length + int(fields[1])
                offset += length + int(fields[2])
    return mapping


def load_dbsnp_placements(ref_dir, unresolved, fetch):
    path = ref_dir / "benchmark_dbsnp_placements.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    if not fetch:
        return cache

    def get_json(url):
        for attempt in range(3):
            try:
                with urlopen(url, timeout=15) as response:
                    return json.load(response)
            except OSError as exc:
                if attempt == 2:
                    return {"retrieval_error": str(exc)}
                time.sleep(2 ** attempt)

    def fetch_record(record):
        rsid = record["variant_id"]
        chrom, pos = record["source_chrom"], record["source_pos_hg19"]
        url = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/"
        refsnp = get_json(url + rsid[2:])
        merged = refsnp.get("merged_snapshot_data", {}).get("merged_into", [])
        if len(merged) == 1:
            refsnp = get_json(url + str(merged[0]))
        sequence = get_json(f"https://api.genome.ucsc.edu/getData/sequence?genome=hg19;"
                            f"chrom={chrom};start={pos - 61};end={pos + 60}")
        placements = []
        for entry in refsnp.get("primary_snapshot_data", {}).get("placements_with_allele", []):
            annot = entry["placement_annot"]
            assemblies = [asm["assembly_name"] for asm in annot["seq_id_traits_by_assembly"]
                          if asm["is_top_level"]]
            if assemblies:
                placements.append(dict(seq_id=entry["seq_id"], opposite=annot["is_aln_opposite_orientation"],
                                       assemblies=assemblies, alleles=[a["allele"]["spdi"] for a in entry["alleles"]]))
        return rsid, dict(placements=placements, dbsnp_response_id=refsnp.get("refsnp_id"),
                          dbsnp_updated=refsnp.get("last_update_date"), dbsnp_error=refsnp.get("retrieval_error"),
                          hg19_flank=sequence.get("dna", ""), hg19_flank_start=sequence.get("start"),
                          hg19_chrom=sequence.get("chrom"), source_pos_hg19=pos,
                          ucsc_error=sequence.get("retrieval_error"))

    with ThreadPoolExecutor(max_workers=3) as pool:
        for rsid, result in pool.map(fetch_record, unresolved):
            if not (result["dbsnp_error"] or result["ucsc_error"]) or rsid not in cache:
                cache[rsid] = result
    path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return cache


def refseq_aliases(path, genome):
    aliases = {}
    if path.exists():
        with path.open() as handle:
            for line in handle:
                if not line.startswith("#"):
                    chrom, *synonyms = line.rstrip("\n").split("\t")
                    if chrom in genome:
                        aliases.update((synonym, chrom) for synonym in synonyms
                                       if synonym.startswith(("NC_", "NW_", "NT_")))
    return aliases


def dbsnp_mapping(record, entry, genome, aliases):
    if (entry.get("hg19_chrom"), entry.get("source_pos_hg19")) != (
        record["source_chrom"], record["source_pos_hg19"]
    ):
        return set()
    ref, alt = record["source_ref"], record["source_alt"]
    if ref not in BASES or alt not in BASES:
        return set()
    flank = entry.get("hg19_flank", "").upper()
    if len(flank) != 121 or flank[60] != ref or entry.get("hg19_flank_start") != record["source_pos_hg19"] - 61:
        return set()
    result = set()
    for placement in entry["placements"]:
        if not any(a.startswith("GRCh38") for a in placement["assemblies"]):
            continue
        chrom = aliases.get(placement["seq_id"])
        if chrom is None:
            continue
        snvs = [a for a in placement["alleles"] if a["inserted_sequence"] in BASES and a["deleted_sequence"] in BASES]
        loci = {(a["position"], a["deleted_sequence"]) for a in snvs}
        if len(loci) != 1:
            continue
        pos, target_ref = next(iter(loci))
        if pos < 60 or pos + 61 > len(genome[chrom]):
            continue
        window = genome[chrom][pos - 60:pos + 61]
        if window[60] != target_ref:
            continue
        target_bases = {a["inserted_sequence"] for a in snvs} | {target_ref}
        for strand, oriented in (("+", window), ("-", window.translate(COMPLEMENT)[::-1])):
            expected_bases = {ref, alt} if strand == "+" else {ref.translate(COMPLEMENT), alt.translate(COMPLEMENT)}
            if not expected_bases <= target_bases:
                continue
            # Corroborate the rsID placement with both anchored reference flanks.
            if all(SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.80
                   for a, b in ((flank[:60], oriented[:60]), (flank[61:], oriented[61:]))):
                result.add((chrom, pos + 1, strand))
                continue
            # A matching official GRCh37 placement also links the two alleles across builds.
            for old in entry["placements"]:
                accession = old["seq_id"]
                same_chromosome = (accession.startswith("NC_") and placement["seq_id"].startswith("NC_")
                                   and accession.split(".")[0] == placement["seq_id"].split(".")[0]
                                   and chrom == record["source_chrom"])
                if not same_chromosome or not any(a.startswith("GRCh37") for a in old["assemblies"]):
                    continue
                old_bases = {a["inserted_sequence"] for a in old["alleles"]
                             if a["position"] + 1 == record["source_pos_hg19"] and a["deleted_sequence"] == ref}
                old_strand = "+" if old["opposite"] == placement["opposite"] else "-"
                if {ref, alt} <= old_bases and old_strand == strand:
                    result.add((chrom, pos + 1, strand))
    return result


def normalize_lifted(record, mapping, genome, dbsnp, aliases):
    source_key = record["source_chrom"], record["source_pos_hg19"]
    chain = mapping.get(source_key, set())
    candidates = {c for c in chain if c[0] in PRIMARY}
    qc = record["variant_qc"]
    metadata = record["source_metadata"]
    uploaded = metadata.get("uploaded_hg38")
    if len(candidates) != 1 and uploaded:
        corroborated = {c for c in chain if f"{c[0]}:{c[1]}" == uploaded}
        if len(corroborated) == 1:
            candidates = corroborated
            qc.append("liftover_disambiguated_by_upload")
    if len(candidates) != 1 and record["variant_id"] in dbsnp:
        entry = dbsnp[record["variant_id"]]
        confirmed = dbsnp_mapping(record, entry, genome, aliases)
        if candidates:
            confirmed &= candidates
        confirmed = {c for c in confirmed if c[0] in PRIMARY} or confirmed
        if len(confirmed) == 1:
            candidates = confirmed
            qc.append("dbsnp_hg38_mapping")
            metadata.update(dbsnp_rsid=entry["dbsnp_response_id"], dbsnp_updated=entry["dbsnp_updated"])
        elif confirmed:
            metadata["dbsnp_candidates"] = sorted(confirmed)
    if not candidates:
        candidates = chain
    if len(candidates) != 1:
        if candidates:
            metadata["liftover_candidates"] = sorted(candidates)
        record["error"] = f"no unique validated hg38 location ({len(candidates)} chain candidates)"
        return
    chrom, pos, strand = next(iter(candidates))
    record.update(chrom=chrom, pos=pos, lift_strand=strand)
    if chrom not in PRIMARY:
        qc.append("hg38_non_primary_contig")
    if uploaded and f"{chrom}:{pos}" != uploaded:
        record["error"] = f"chain mapping {chrom}:{pos} disagrees with uploaded hg38 {uploaded}"
        return
    ref = record["source_ref"]
    alts = set(filter(None, record["source_alt"].split(",")))
    if strand == "-":
        ref = ref.translate(COMPLEMENT)
        alts = {a.translate(COMPLEMENT) for a in alts}
    actual = genome[chrom][pos - 1:pos]
    if not ref:
        ref = actual
        qc.append("source_ref_missing_used_hg38")
    elif ref != actual and actual in alts and ref in BASES:
        alts = (alts - {actual}) | {ref}
        ref = actual
        qc.append("hg38_ref_alt_swapped")
    record.update(ref=ref, alt=",".join(sorted(alts)))


def validate(record, genome):
    record.update(assembly="hg38", status="invalid" if record.get("error") else "ready")
    if record["status"] == "invalid":
        return
    ref, alt = record["ref"], record["alt"]
    alts = set(filter(None, alt.split(",")))
    qc = record["variant_qc"]
    if not alts:
        qc.append("missing_alt")
    elif not alts <= BASES or ref in alts:
        qc.append("invalid_alt")
    elif len(alts) > 1:
        qc.append("multiple_tested_alts")
    if ref not in BASES:
        record.update(status="invalid", error=f"invalid hg38 REF {ref!r}")
        return
    try:
        region = centered_variant_region(genome, record["chrom"], record["pos"], ref)
    except (ValueError, KeyError) as error:
        record.update(status="invalid", error=str(error))
        return
    record.update(region_start=region.start, region_end=region.end, target_offset=SEQ_LEN // 2,
                  sequence_sha256=hashlib.sha256(region.sequence.encode("ascii")).hexdigest())
    if set(region.sequence) - BASES:
        qc.append("ambiguous_base_in_window")


def build(data_dir, output_dir, fetch_dbsnp):
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = data_dir / "reference"
    genome = Fasta(str(ref_dir / "hg38.fa"), as_raw=True, sequence_always_upper=True, rebuild=False)
    audits = {dataset: {} for dataset in DATASETS}
    records = {
        "lee": list(lee_records(data_dir / "lee", audits["lee"])),
        "guo": list(guo_records(data_dir / "guo", audits["guo"])),
        "koornstra": koornstra_tables(data_dir / "koornstra", audits["koornstra"]),
    }
    to_lift = records["guo"] + records["koornstra"]
    mapping = lift_points(ref_dir / "hg19ToHg38.over.chain.gz",
                          ((row["source_chrom"], row["source_pos_hg19"]) for row in to_lift),
                          set(genome.keys()))
    unresolved = [row for row in to_lift if row["variant_id"].startswith("rs")
                  and len({c for c in mapping.get((row["source_chrom"], row["source_pos_hg19"]), set())
                           if c[0] in PRIMARY}) != 1]
    dbsnp = load_dbsnp_placements(ref_dir, unresolved, fetch_dbsnp)
    aliases = refseq_aliases(ref_dir / "hg38.chromAlias.txt", genome)
    for record in to_lift:
        normalize_lifted(record, mapping, genome, dbsnp, aliases)

    all_records, issues = [], []
    for dataset, selected in records.items():
        observed = Counter(row["label"] for row in selected)
        if observed != EXPECTED[dataset]:
            raise ValueError(f"{dataset}: observed labels {dict(observed)}, expected {EXPECTED[dataset]}")
        ids = Counter(row["variant_id"] for row in selected)
        normalized = Counter((row["chrom"], row["pos"], row["ref"], row["alt"])
                             for row in selected if "ref" in row)
        for row in selected:
            row["record_id"] = f'{dataset}:{row["source"].rsplit("#", 1)[-1]}:{row["source_row"]}'
            validate(row, genome)
            qc = row["variant_qc"]
            if ids[row["variant_id"]] > 1:
                qc.append("duplicate_source_id")
            if "ref" in row and normalized[row["chrom"], row["pos"], row["ref"], row["alt"]] > 1:
                qc.append("duplicate_normalized_variant")
            row["variant_qc"] = ",".join(qc)
            row["source_metadata"] = json.dumps(row["source_metadata"], sort_keys=True, separators=(",", ":"))
            if qc or row.get("error"):
                issues.append(row)
        audits[dataset].update(expected=EXPECTED[dataset], observed=dict(observed),
                               status=dict(Counter(row["status"] for row in selected)),
                               qc=dict(Counter(flag for row in selected for flag in row["variant_qc"].split(",") if flag)))
        write_tsv(output_dir / f"{dataset}_manifest.tsv", MANIFEST_FIELDS, selected)
        all_records.extend(selected)
    genome.close()
    write_tsv(output_dir / "manifest.tsv", MANIFEST_FIELDS, all_records)
    write_tsv(output_dir / "manifest_issues.tsv", MANIFEST_FIELDS, issues)
    sample_fields = ("control_sample_rank", "variant_id", "source_row", "source_chrom", "source_pos_hg19",
                     "source_ref", "source_alt", "chrom", "pos", "ref", "alt", "status")
    write_tsv(output_dir / "koornstra_control_sample.tsv", sample_fields,
              ({k: row.get(k, "") for k in sample_fields}
               for row in records["koornstra"] if row["label"] == "non-emVar"))
    (output_dir / "manifest_summary.json").write_text(json.dumps(audits, indent=2, sort_keys=True) + "\n")
    for dataset, audit in audits.items():
        print(dataset, audit["observed"], audit["status"], audit["qc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--fetch-dbsnp", action="store_true", help="Refresh public dbSNP and hg19 evidence for unresolved rsIDs")
    args = parser.parse_args()
    build(args.data_dir, args.output_dir, args.fetch_dbsnp)
