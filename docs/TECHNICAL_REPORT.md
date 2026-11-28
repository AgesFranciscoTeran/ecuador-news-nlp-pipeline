# Technical report: a dated, layout-aware text corpus from 747,543 scanned newspaper pages

Francisco Terán · Universidad San Francisco de Quito · November 2026

This report describes the methods, evaluation protocol and results of the pipeline in this
repository. Implementation notes are in Spanish: [`ocr_vl/docs/`](../ocr_vl/docs/) for
the current OCR and [`corpus_v1.md`](corpus_v1.md) for the first version of the corpus.

---

## 1. Problem

The USFQ DataHub lab holds page scans of Ecuador's three national newspapers of record,
*El Comercio* (Quito), *El Telégrafo* and *El Universo* (Guayaquil), from 2001 to 2022.
Research uses of this archive, such as news-based measures of economic uncertainty or
nowcasting signals, need text dated to the day and comparable across papers and years.
The archive provides neither: it is images, and their dates live in folder names.

**Archive.** After excluding material for stated reasons (§3), 747,543 pages: 265,830
from *El Comercio*, 209,647 from *El Telégrafo* and 272,066 from *El Universo*.

**Constraints.**
- No ground truth exists. Hand transcription of a newspaper page takes hours.
- Compute is a GPU server shared by dozens of people; this project may use two GPUs.
- The newspapers hold the rights to their content: nothing from the archive is
  redistributed, and figures are minimal crops.

---

## 2. Version 1 and what it taught

The first version (February–August 2026) built the whole chain: OCR with Docling + Surya
over ~760k images (structure kept as `docling.json`), segmentation of pages into articles by
their headings, a cascade of dating strategies, cleaning that marks rather than deletes
non-article rows, an audit against web-scraped news, a merge of both sources with
per-article deduplication, and a LanceDB index of 9.48 M passages embedded with
multilingual-e5-large. Measuring retrieval recall against exact search showed that the
engine's default index gave 51.7 % recall; the rebuilt index reaches 100 % with a date
window and 98.3 % without.

Its corpus-level OCR quality metric, the share of tokens that are plausible Spanish words,
gave a median of 99.3 % per page. That metric turned out to be blind to the main failure.
When the second version measured engines against references transcribed by hand (§4),
Docling + Surya had a **26.23 % character error rate** on newspaper paragraphs. A page can be
made entirely of valid words and still be wrong if text is dropped or columns are
interleaved. The lesson shaped version 2: measure against references before scaling, and
treat corpus-level signals as signals, not as accuracy.

---

## 3. Data preparation

**Reconnaissance before transfer.** A portable `sh` script describes the archive inside
its container (counts, extensions, depth, ~500 paths spread across the tree) without
opening an image, and a diagnostic decides whether dates can be parsed from paths. That
question decides whether the rest makes sense, and it is answered before moving any data.

**Inventory.** Paper, year and month are parsed from all paths, with zero failures. Three
properties of this archive drive the parser:
- numbered folders are volume indices (`03 julio-septiembre`), so months are read **by
  name**; a numeric month is accepted only right after a year and only if no month name
  appears anywhere in the path;
- the collection range (`2001-2022`) is removed before looking for the year;
- real typos are handled (*octube*: 1,008 pages).

Excluded, each for a reason: the magazine *Vistazo* (14,357 pages; folders number issues,
not dates), flattened duplicate copies (2,090), the Windows recycle bin (1,038) and the 15
pages reserved as ground truth.

**Sampling.** Pages are allocated to each paper × year × month cell in proportion to its
volume, with a minimum of one per cell; remainders go to the largest fractional parts.
With 757 cells the minimum fixes 42 % of an 1,800-page sample, which pulls the allocation
toward uniform; the resulting deviation from the archive is at most 1.3 points per paper.
Two samples exist: seed 42 (validation, September 2026) and seed 2026, drawn from the
inventory minus the first sample and minus failed pages, so the two are disjoint.

---

## 4. OCR version 2

### 4.1 Models

| Stage | Model | Role |
|---|---|---|
| Layout | PP-DocLayoutV3 | blocks, labels (text, title, headline, image, caption, header, table…), reading order |
| Reading | PaddleOCR-VL-1.6 (0.9 B) | transcribes each cropped block at native resolution; served with vLLM |

### 4.2 Engine selection

Pilot sample: 15 pages, five per paper, 2004–2022, chosen to span layouts. References
transcribed by hand: 13 paragraphs, 163 page elements and the 15 printed dates.

| Engine | CER (13 paragraphs) |
|---|---|
| **PP-DocLayoutV3 + PaddleOCR-VL-1.6, final configuration** | **0.42 %** |
| Qwen2.5-VL | 5.73 % |
| dots.mocr | 12.09 % |
| Docling + Surya (version 1) | 26.23 % |
| olmOCR 2 | 47.11 % |

### 4.3 Configuration by ablation

| Parameter | Setting | Evidence |
|---|---|---|
| `layout_unclip_ratio` | 1.1 | 1.0 → 1.1 cuts CER from 1.21 % to 0.42 %; tight crops clip line ends |
| `repetition_penalty` | 1.0 | 1.05 / 1.1 raise CER to 0.71 % / 0.81 %; repetition is legitimate in classifieds |
| `use_doc_unwarping` | off | improves body text, but exact dates fall from 13/15 to 5/15 |
| `temperature` | 0 | no measurable accuracy effect; set for reproducibility |
| `layout_threshold` | 0.2 | accepts low-confidence boxes |
| `use_ocr_for_image_block` | on | reads text inside ads and photographs |

### 4.4 Dating each page

The layout model resizes the page to 800 × 800 px without preserving the aspect ratio: a
3,268 × 5,541 px page is compressed ×4.1 horizontally and ×6.9 vertically, so the ~20 px
folio line arrives with ~3 px and is often missed. A second pass processes only the top
fraction of the page:

| Header strip | Exact dates (15 pages) |
|---|---|
| 6 % | 13 |
| 10 % | 14 |
| 15–30 % | **15** |
| full page | 13 |

The front page sets the minimum (its date sits under the logo, at 11 % of the height); 20 %
is used. The date is taken from the **topmost** block of the strip, because court-notice
pages carry one date per notice. Date patterns require day, month name and year; a day
and month without a year are accepted only after a weekday, because Quito and Guayaquil
streets are named after dates (*Av. 10 de Agosto*, *6 de Diciembre*).

**Reconciliation with the path.** The path gives a range (a day, a fortnight or a month).
If the folio date falls inside it, the page gets a day-level date (`cabecera`). If no
folio date is read, the path's date is used at its granularity (`ruta`). If they disagree,
the path wins at its granularity and the page is flagged (`revisar`).

### 4.5 Output

One folder per page, named after its relative path: `*_res.json` with every block's label,
box, polygon, reading position and text, and `meta.json` with the reconciled date, its
source and granularity, block and character counts, quality signals, processing time and
the exact configuration.

---

## 5. Evaluation

| Level | Sample | Reference | Measures |
|---|---|---|---|
| Pilot | 15 pages | hand transcription | accuracy of text, layout and dates |
| External validation | 60 pages of sample 1 | LLM judge, verified by a person | accuracy at a larger scale |
| Stability | 100 pages × 15 runs | another run | reproducibility |
| Population | 747,540 pages | none | automatic signals |

**Pilot.** CER 0.42 %; 149 of 163 page elements found; 15 of 15 dates exact.

**External validation.** Fernando Soto evaluated 60 pages of the 1,800-page sample 1 against
references produced by an LLM judge and verified by a person: **CER 0.29 %** and **93.5 %**
of sections detected.

**Stability.** The same 100 pages were processed 15 times (§6). Block counts per page were
identical in every run; line-level similarity between any two runs averaged 0.96–0.97,
including against the September validation run; only 12–30 % of pages were byte-identical.
The layout model is deterministic, while the reader varies slightly with the composition of
vLLM batches even at temperature 0. The concurrency setting does not change the text more
than a repeated run does.

**Population signals.**

| Signal | Value |
|---|---|
| Date from the printed folio / path only / flagged | 92.9 % / 4.8 % / 2.3 % |
| Day-level date | 94.5 % |
| Folio read, by paper | *El Comercio* 95.7 % · *El Universo* 96.5 % · *El Telégrafo* 84.6 % |
| Near-empty pages (< 200 characters) | 0.22 % |
| Characters from impossible scripts | 0.09 % of all text; on 51 % of pages |
| Pages with more than 1 % / 10 % of them | 0.44 % / 0.18 % |

*El Telégrafo* 2018–2019 is the one systematic gap: the folio is read on 4–6 % of pages and
18–22 % are flagged, consistent with a layout redesign. On sample 2 (160,680 blocks), the
impossible characters are mostly Arabic (14,055) and CJK (10,771), then Cyrillic (2,183) and
the replacement character (948). The picture is of two different failure modes: isolated
invented characters, frequent and harmless in volume, in regions without readable text;
and a small tail of pages where the reader loops, which are the ones to review.

---

## 6. Throughput on shared GPUs

**Grid search.** 100 fixed pages, one vLLM server per GPU, every configuration from a clean
start, throughput measured at steady state. Round 1 crossed 2, 3 and 4 client processes per
GPU with 10, 15 and 20 concurrent requests per process; round 2 repeated 4, 5 and 6
processes twice at concurrency 10.

| Processes per GPU | CONC 10 | CONC 15 | CONC 20 |
|---|---|---|---|
| 2 | 29.4 pages/min | 38.1 | 39.3 |
| 3 | 47.4 | 47.7 | 48.1 |
| 4 | 59.8 | 57.9 | 55.3 |

Round 2: 4 processes 39.0 / 56.7, 5 processes 58.4 / 51.4, 6 processes 61.9 / 49.0. The
number of client processes dominates; concurrency matters only with two. Throughput
plateaus at 55–60 pages/min from four processes, while GPU utilization stays mostly at
30–60 %: the bottleneck is client-side (layout inference, cropping, request preparation),
not the reader. The first configuration after a server start is always slow (warm-up), and
the spread between repetitions (±10 pages/min) exceeds the differences between 4, 5 and 6
processes. Chosen: 4 processes per GPU, concurrency 10. 1,500 page runs, zero errors.

**Availability.** A per-minute sampler recorded memory, utilization and process owners on
all eight GPUs for one week. On the two assigned GPUs, other users held memory (≈14 GB and
≈56 GB on average) but used almost no compute (1.8 % and 0.3 %); one GPU was free of other
users 59–80 % of weekday time, depending on the hour, and mostly taken at the weekend. Since
memory, not compute, was the binding resource and it sufficed at all hours, the run was
launched without waiting for a window.

**The run.** 747,540 of 747,543 pages between 28 October and 10 November 2026 (12.4 days),
41.9 pages/min on average, median 7.5 s per page (p90 23.4 s, p99 45.3 s), 115 GB of output.
The run lives in a container of the lab's base image with the Python environments mounted
read-only and the archive mounted read-only; the container publishes no ports and sees only
its two GPUs. Workers skip finished pages, so any restart resumes; a supervisor relaunches
crashed workers and exits with an error if a model server stops responding, so that Docker
restarts the container. None of this was needed: zero restarts.

The three failures share a cause: the layout model proposed a degenerate box (27 × 5,447 px,
27 × 5,613 px, 2,705 × 10 px: a rule or column edge), which the reader's image processor
rejects, failing the page. The layout model is deterministic, so retrying does not help;
filtering degenerate boxes before reading would.

The sustained rate was 25–30 % below the grid's plateau. The cause was not isolated;
candidates are sustained load from other users, the tail of slow pages that 100 pages
barely sample, and host CPU contention. Short benchmarks chose the configuration well but
overestimated the absolute rate.

---

## 7. Threats to validity

- **Few references.** Accuracy rests on 13 hand-transcribed paragraphs and 60 pages with an
  LLM-made reference. The latter may favour vision-based readers.
- **Selection of the pilot.** The 15 pilot pages were chosen to span layouts, not sampled;
  the per-paper and per-period accuracy of the population is not measured.
- **Signals are not accuracy.** Population figures detect missing dates, empty pages and
  non-Latin hallucinations; they cannot detect plausible Latin-alphabet errors or reading
  order mistakes.
- **Reading order.** Order is evaluated only implicitly (through paragraph CER); interleaved
  columns across articles are not measured, and they matter for article reconstruction.

---

## 8. Next steps

1. **Articles.** Define "article" on page images with human labels, starting from about 400
   pages labelled for articles in an earlier project (Pablo Herrera) and a labelling tool in
   development (Fernando Soto), then build and evaluate grouping rules or a fine-tuned layout
   model on the stored blocks.
2. **Corpus and vector index on the v2 output**, reusing the v1 stages for dating fallbacks,
   cleaning, merge with web-scraped news and indexing.
3. **Targeted fixes:** folio reading for *El Telégrafo* 2018–2019, filtering degenerate
   boxes, re-reading the 1,329 looping pages.
4. **A larger hand-made reference**, stratified by paper and decade.

---

## 9. Reproducibility

The repository contains the code, both samples (paths only), the configuration and the tests.
Seeds are fixed (42 and 2026). Re-running `excluir.py` and `muestrear.py` on the inventory
reproduces sample 2 byte for byte. Every `meta.json` records the configuration it was produced
with. Page images, OCR output and the corpus remain on the lab's server and backups.
