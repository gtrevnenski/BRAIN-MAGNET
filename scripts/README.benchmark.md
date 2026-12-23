# BRAIN-MAGNET reference CB benchmark

Run from the repository root on Snellius. The benchmark uses the pretrained NSC checkpoint and the existing Python and custom SHAP setup from smoke job 30496292. The submission defaults to that job’s A100 partition, one GPU, four CPUs and 32 GB RAM. On this checkout the interpreter is /gpfs/home1/rdeng/py3/bin/python with the import paths in benchmark_env.sh.

`pos` is a 1-based hg38 position. `region_start` and `region_end` give the 0-based, half-open 1,000-bp reference window. The tested base is at zero-based offset 500. `sequence_sha256` identifies the exact input and lets identical windows share one calculation. Every source record stays in the output.

`prediction` is the model output for the reference window. `cb_raw` is the absolute contribution of the observed reference nucleotide at the target, computed with the smoke-tested hypothetical DeepSHAP implementation and 100 dinucleotide-shuffled backgrounds. Every window starts with seed 913. The score measures reference nucleotide importance. Every output score comes from fresh reference-window inference.

## Benchmark downloads

The [benchmark v1.0.0 release](https://github.com/gtrevnenski/BRAIN-MAGNET/releases/tag/benchmark-v1.0.0) contains 23,304 scored records.

| Dataset | Records | TSV |
| --- | ---: | --- |
| Lee | 7,079 | [Download](https://github.com/gtrevnenski/BRAIN-MAGNET/releases/download/benchmark-v1.0.0/lee_bm_complete.tsv) |
| Guo | 2,221 | [Download](https://github.com/gtrevnenski/BRAIN-MAGNET/releases/download/benchmark-v1.0.0/guo_bm_complete.tsv) |
| Koornstra | 14,004 | [Download](https://github.com/gtrevnenski/BRAIN-MAGNET/releases/download/benchmark-v1.0.0/koornstra_bm_complete.tsv) |

## Input reconciliation

- Lee uses Table S1B labels and the matching uploaded BED and VCF. The selection includes all 683 emVars and 6,396 MPRA-nonallelic records.
- Guo uses the 2,221 original oligo-design loci and 892 annotated daSNVs in Supplementary Data 3. The uploaded rank CSV contributes labels and hg38 coordinates for cross-checks, along with the BED and VCF position audit. Nineteen non-daSNV loci have a documented REF oligo and no documented ALT in the oligo or raw-count tables. Their ALT is blank, `variant_qc` records it, and reference CB is still scored. Test records with several documented ALTs keep them in a comma-separated field.
- Koornstra uses all 7,002 hNSC emVars. The 7,002 controls were drawn without replacement using Python 3.9’s `random.Random(42).sample` over the uploaded control table in file order. The table contains 477,055 controls. `koornstra_control_sample.tsv` records the selected variant IDs and draw order.
- Guo and Koornstra source hg19 base positions are mapped using the supplied UCSC chain. For unresolved rsIDs, dbSNP placements were accepted when supported by the original alleles and the local reference context or the matching official GRCh37 placement. Five Koornstra loci use hg38 non-primary contigs and carry an explicit flag. Allele changes between reference assemblies are recorded in `variant_qc`, with the original alleles preserved.

A fresh checkout needs the uploads, the two Guo supplement spreadsheets under data/guo with their downloaded filenames, and the UCSC chromosome alias table. [Guo Supplementary Data 3](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41588-023-01533-5/MediaObjects/41588_2023_1533_MOESM6_ESM.xlsx), [Guo Supplementary Data 5](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41588-023-01533-5/MediaObjects/41588_2023_1533_MOESM8_ESM.xlsx), [UCSC hg38 chromosome aliases](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromAlias.txt).

The alias table resides at data/reference/hg38.chromAlias.txt. The cached placement evidence is data/reference/benchmark_dbsnp_placements.json. Keep it with the original input files to reproduce the mapping from the same public records. Pass `--fetch-dbsnp` to the manifest builder to refresh evidence from dbSNP and UCSC.

## Run and resume

```bash
mkdir -p logs
source scripts/benchmark_env.sh
"$BRAIN_MAGNET_PYTHON" scripts/benchmark_manifest.py
"$BRAIN_MAGNET_PYTHON" scripts/benchmark.py plan pilot
sbatch --parsable --time=00:05:00 --array=0-1 scripts/benchmark.sbatch pilot
```

Once both pilot tasks finish, run the verification and plan the full array. The verifier checks finite scores and agreement between two runs in reverse order. The full plan reuses verified pilot windows with the same sequence hash.

```bash
"$BRAIN_MAGNET_PYTHON" scripts/benchmark.py verify-pilot
"$BRAIN_MAGNET_PYTHON" scripts/benchmark.py plan full --chunk-size 250
last_task=$(python3 -c 'import json; print(len(json.load(open("results/benchmark/full/plan.json"))["chunks"])-1)')
sbatch --parsable --time=00:05:00 --array="0-${last_task}%20" scripts/benchmark.sbatch full
```

Each task loads the model once and commits one SQLite row per window. Resubmit an interrupted task with the same array index and plan to resume. Add `--retry-errors` after `full` to retry its recorded scoring failures. Plan snapshots record source hashes, checkpoint and reference index hashes, and the manifest used by each stage. After all tasks finish, assemble the three complete TSVs and the failure and count reports.

```bash
"$BRAIN_MAGNET_PYTHON" scripts/benchmark.py gather
```

Outputs are in results/benchmark. Start with `summary.tsv`, `failed_variants.tsv`, `manifest_issues.tsv` and `pilot/summary.json` for verification and `manifest.tsv` and `koornstra_control_sample.tsv` for the AlphaGenome join.
