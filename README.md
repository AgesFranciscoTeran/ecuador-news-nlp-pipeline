# From scanned newspapers to a dated, layout-aware text corpus

**An OCR + NLP pipeline for 747,543 pages of Ecuador's national press, 2001–2022.**

Two decades of *El Comercio*, *El Telégrafo* and *El Universo* exist at the USFQ DataHub
lab only as page scans: hundreds of thousands of images with no text, and with dates
recorded in folder names that are inconsistent and sometimes give only the month. This project
turns that archive into text that can be searched, dated to the day and counted over time,
the raw material for measures such as an economic-uncertainty index built from news.

The current version reads every page with a layout model and a vision-language reader,
keeps each block's position, type and reading order, and dates each page from its own
printed folio. It was chosen by measurement, configured by ablation, and run over the
whole archive on two shared GPUs.

> **Code only.** Page images, OCR output and the corpus are not in this repository. The
> newspapers hold the rights to their content. The one figure below is a small crop of a
> 2004 page, with photographs blurred.

---

## At a glance

| | |
|---|---|
| Pages processed (OCR v2) | **747,540** of 747,543, in 12.4 days on 2 shared H200 GPUs |
| Output | 8.84 billion characters in 65.8 million layout blocks, each with type, box and reading order |
| Character error rate, pilot (13 paragraphs transcribed by hand) | **0.42 %**; the previous engine, Docling + Surya: 26.23 % |
| Character error rate, 60 pages of the validation sample | **0.29 %** (reference: LLM judge, verified by a person) |
| Pages dated from their printed folio | **92.9 %**; dated to the exact day: 94.5 % |
| Characters from impossible scripts (hallucination signal) | 0.09 % of all text; 0.18 % of pages above 10 % |
| Reproducible samples | two stratified samples of 1,800 pages, disjoint, covering all 757 paper × year × month cells |
| Corpus v1 (previous OCR): master corpus / vector index | 9.08 M rows / 9.48 M passages, 100 % recall with a date window |

---

## Two versions

**Version 1 (February–August 2026)** built the whole chain: OCR with Docling + Surya,
article segmentation by headings, a cascade of dating strategies, cleaning, a merge with
web-scraped news, and a LanceDB vector index with measured recall. It is documented in
[`docs/corpus_v1.md`](docs/corpus_v1.md) (Spanish).

**Version 2 (September–November 2026)** replaced the weakest link. A pilot with
hand-checked references showed that the v1 engine had a 26 % character error rate on
newspaper columns, while the corpus-level quality metric of v1 (median 99.3 % valid
Spanish words per page) had not flagged a problem: word validity cannot see text that is
missing or read out of order. Version 2 is in [`ocr_vl/`](ocr_vl/). Rebuilding the corpus
and the vector index on its output is the next step.

---

## Pipeline (version 2)

```mermaid
flowchart LR
    A[747k page scans] --> B[Reconnaissance<br/>and inventory<br/>dates from paths]
    B --> C[Stratified samples<br/>paper × year × month]
    C --> D[Pilot<br/>5 engines, ablations]
    B --> E[Layout<br/>PP-DocLayoutV3]
    E --> F[Block reading<br/>PaddleOCR-VL<br/>vLLM]
    B --> G[Header strip<br/>second pass]
    G --> H[Date reconciliation<br/>folio vs path]
    F --> I[Per-page JSON<br/>blocks, boxes, order, date]
    H --> I
    I -.-> J[Next: articles<br/>from human labels]
    I -.-> K[Corpus and vector<br/>index, stages of v1]
```

## What the output looks like

![Layout blocks on a 2004 page](docs/img/pagina_bloques.jpg)

*El Universo, 7 September 2004 (crop; photographs blurred). Top: the header strip, read in a
second pass; the folder only gives the month, and the exact day comes from this printed
date. Bottom: caption (6), headline (7) and the article columns (8–14) numbered in reading
order. Every block is stored with its type, box, reading order and text.*

---

## Key design decisions

1. **The OCR was chosen by measurement, not by reputation.** Five engines were scored on
   13 paragraphs from 15 pages of the three papers (2004–2022), transcribed by hand:
   PaddleOCR-VL with PP-DocLayoutV3 reached 0.42 % character error, against 5.73 % for
   Qwen2.5-VL, 12.09 % for dots.mocr, 26.23 % for Docling + Surya and 47.11 % for olmOCR 2.
   The candidate came from a proof of concept by Fernando Soto.

2. **The configuration was set by ablation.** Enlarging each layout box by 10 % before
   cropping cut the error from 1.21 % to 0.42 % (tighter crops clip characters at line
   ends). A repetition penalty made things worse (0.71–0.81 %): in newspapers repetition
   is legitimate, as in classified ads. Page dewarping improved body text but destroyed
   the header strip, dropping exact dates from 13/15 to 5/15, so it is off.

3. **Each page is dated from its own folio.** The layout model squeezes the page to
   800 × 800 px without keeping its aspect ratio, so the 20 px line carrying the printed
   date arrives with 3 px. A second pass reads only the top 20 % of the page, where that
   line survives (15/15 exact dates in the pilot, against 13/15 from the full page). The
   folio date is then reconciled with what the folder path says: agreement gives a
   day-level date, disagreement is flagged for review and falls back to the path. A day
   and month without a year are accepted only after a weekday, because street names like
   *Av. 10 de Agosto* would otherwise read as dates.

4. **Decide whether the archive is datable before moving a single image.** A read-only
   reconnaissance and a full inventory parse paper, year and month from 747,543 paths with
   zero failures. The parser reads months by name, never by folder number, because
   numbered folders in this archive are volume indices; it also survives real typos
   (*octube*, 1,008 pages). The recycle bin, flattened duplicate copies and a magazine
   with issue-numbered folders are excluded for stated reasons, not by default.

5. **Samples are stratified and reproducible.** Every paper × year × month cell gets
   pages in proportion to its volume, with a minimum of one, under a fixed seed; the
   deviation from the archive is at most 1.3 points per paper. A second sample was drawn
   from the inventory minus the first one, so evaluations never reuse a page.

6. **A two-week run on shared GPUs was engineered, not hoped for.** A grid search over
   processes per GPU and request concurrency (15 runs of the same 100 pages) found a
   plateau of 55–60 pages/min from four processes per GPU, with the GPU itself not
   saturated. A week of per-minute GPU sampling showed that other users reserve memory but
   barely compute, so there was no time window worth waiting for. The run itself is
   resumable, supervised (crashed workers relaunch; an unresponsive model server restarts
   the container) and isolated (no published ports, read-only archive, only the assigned
   GPUs). It finished without a single restart.

7. **Keep the structure; defer the articles.** Grouping blocks into articles is a
   different problem from reading them, and it needs a definition of "article" grounded in
   human labels on page images. The output keeps every block's type, box and reading order
   so that article segmentation can be built and evaluated later on the extracted text,
   starting from an existing set of about 400 pages labelled for articles by Pablo
   Herrera.

---

## Evaluation

Four levels, from most to least controlled. They answer different questions and are not
interchangeable. Details in [`ocr_vl/docs/evaluacion.md`](ocr_vl/docs/evaluacion.md).

| Level | Sample | Reference | Result |
|---|---|---|---|
| Pilot | 15 pages, 13 paragraphs, 163 page elements | transcribed by hand | CER 0.42 %; 149/163 elements found; 15/15 dates |
| External validation | 60 pages of sample 1 | LLM judge, verified by a person | CER 0.29 %; 93.5 % of sections detected |
| Stability | 100 pages × 15 runs | another run | identical block counts; ~96 % line similarity between runs |
| Population | 747,540 pages | none: automatic signals | see below |

**Stability.** With temperature 0 one would expect identical text across runs; only 12–30 %
of pages are identical between two runs, yet block counts never change and line similarity
stays around 0.96 whatever the concurrency. The layout model is deterministic; the reader
varies slightly with vLLM's batching. This measures reproducibility, not accuracy.

**Dating across the population.**

| Source of the date | Pages | Share |
|---|---|---|
| Printed folio, consistent with the path | 694,323 | 92.9 % |
| Path only (folio not read) | 36,132 | 4.8 % |
| Folio and path disagree: flagged for review | 17,085 | 2.3 % |

The folio is read on 95.7 % of *El Comercio* and 96.5 % of *El Universo* pages, but only
84.6 % of *El Telégrafo*: in 2018–2019 that paper's folio is read on 4–6 % of pages,
probably because of a layout redesign.

**Hallucination signals.** The reader sometimes emits characters that cannot occur in
Spanish-language newspapers (Arabic, CJK, Cyrillic, Greek, Hebrew, kana). They appear on
51 % of pages but are 0.09 % of all characters, mostly in regions without readable text
such as photographs and margins. A minority of pages loop: 1,329 (0.18 %) have more than
10 % of such characters and are the candidates for review. These signals cannot detect
invented text in the Latin alphabet.

**Throughput.** Grid search, 100 pages per configuration ([details](ocr_vl/docs/rendimiento.md)):

| Processes per GPU | CONC 10 | CONC 15 | CONC 20 |
|---|---|---|---|
| 2 | 29.4 pages/min | 38.1 | 39.3 |
| 3 | 47.4 | 47.7 | 48.1 |
| **4** | **59.8** | 57.9 | 55.3 |

Five and six processes did not improve consistently: repetitions varied by ±10 pages/min,
more than the differences between configurations. The full run averaged 41.9 pages/min,
25–30 % below the grid's plateau. The cause was not diagnosed: the grid was good for
choosing a configuration but overestimated the absolute rate of a two-week run.

---

## Limitations

- **Accuracy is measured on few pages:** 15 with hand-made references and 60 with an
  LLM-made reference checked by a person. Across the population there are only automatic
  signals.
- **No articles yet.** Text comes in layout blocks with reading order; grouping them into
  articles is the next stage and requires human labels.
- **The corpus and the vector index still come from v1.** Their numbers describe the v1
  OCR; they must be rebuilt on the v2 output.
- **Known gaps:** *El Telégrafo* 2018–2019 dates stay at the path's granularity; text inside
  ads and logos is captured partially; 3 pages failed on degenerate layout boxes; the
  magazine *Vistazo* (14,357 pages) is excluded because its folders number issues, not
  dates.

---

## Running it

Requirements: an NVIDIA GPU with 16 GB or more, Python 3.12, PaddlePaddle 3.3 and
PaddleOCR 3.x for the layout model (3.7.0 in the full run), and vLLM 0.29 to serve
PaddleOCR-VL (≈1 GB of model weights, downloaded on first use).

```bash
cd ocr_vl
cp config.example.env config.env                   # archive path, GPUs, parameters
bash scripts/instalar.sh                           # or instalar_contenedor.sh inside an image
python3 scripts/inventario.py /path/to/archive datos/inventario.csv
python3 scripts/muestrear.py datos/inventario.csv datos/muestra.csv 1800 --semilla 42
bash scripts/poblacion_ctl.sh lanzar               # full run in a container; 'estado' to follow
python3 -m unittest discover -s tests -v           # no GPU or images needed
```

[`ocr_vl/docs/runbook.md`](ocr_vl/docs/runbook.md) walks through every step with what to
check before moving on; [`ocr_vl/docs/entorno.md`](ocr_vl/docs/entorno.md) covers the
server setup and the known traps. The tests run on synthetic paths and folios.

---

## Repository

```
ocr_vl/                 OCR version 2 (current): PP-DocLayoutV3 + PaddleOCR-VL
  scripts/              reconnaissance, inventory, sampling, dating, processing,
                        verification, grid search, GPU sampling, full-run supervisor
  docs/                 runbook, environment, sampling, evaluation, throughput (Spanish)
  datos/                the two 1,800-page samples (paths only)
  tests/                tests on synthetic data
runner/                 corpus stages 1–8 of version 1: dating, cleaning, audit,
                        coverage, merge, vector index, recall measurement, query
docling_suryaOCR.py     OCR version 1 (Docling + Surya), with its Dockerfile,
Dockerfile, deploy.sh   installer and deployment scripts
docs/corpus_v1.md       version 1: stages 0–8 and their results (Spanish)
docs/entorno_ocr.md     version 1 environment and compatibility patches (Spanish)
docs/img/               figure
```

Documentation: [technical report](docs/TECHNICAL_REPORT.md) (English) ·
[OCR v2](ocr_vl/README.md) and [corpus v1](docs/corpus_v1.md) (Spanish). Code, comments and
per-stage notes are in Spanish, the language of the newspapers.

---

## Authorship and credits

Designed and built by **Francisco Terán** (Applied Mathematics and Computing, Universidad
San Francisco de Quito) as a research assistant at the USFQ DataHub lab, which provided the
archive and the GPU server.

- **Fernando Soto** proposed PaddleOCR-VL through a proof of concept, and evaluated the
  1,800-page validation sample (CER 0.29 %, 93.5 % section detection on 60 pages).
- **Pablo Herrera** ([@Pablouski7](https://github.com/Pablouski7)) built the web-scraped
  news corpus merged in version 1 and the article-labelled page dataset that the next
  stage starts from.

Code and documentation were written with the help of an AI coding assistant (Anthropic's
Claude), under the author's direction; problem framing, design decisions and evaluation
protocol are the author's.

Code released under the [MIT License](LICENSE). The newspapers' content belongs to their
publishers and is not included.

*Status: November 2026.*
