# Beneath the words

**Does the geometry of what language models represent survive a change of model?**
Isabela de Paulo · AI Alignment Hackathon in Brazil 2026 · Track 5, Plato's Key and shared representations.

- Paper (2 pages): [paper.pdf](paper.pdf)
- Everything for the study lives in [`pesquisas/geometria-platonica/`](pesquisas/geometria-platonica): one pre-registration, script, result, validation and log per test. Pre-registrations and logs are in Portuguese; the paper is in English. A Portuguese summary of the whole series is in [`sintese.md`](pesquisas/geometria-platonica/sintese.md).

## Main tests reported in the paper

| Test | Question | Pre-registration | Script | Result |
|---|---|---|---|---|
| 8 | Gemma 2 2B ↔ Qwen 2.5 1.5B: one rotation enough? | `preregistro-ponte.md` | `ponte.py` | `resultado-ponte-formato.json`, `resultado-ponte-leitura.json` |
| 12b | Pythia 70M–2.8B, untrained control, training checkpoints | `preregistro-escada.md` | `escada.py`, `camadas_escada.py` | `resultado-escada*.json` |
| 13 | Does a truth direction cross the rotation? Do true sentences fit better? | `preregistro-verdade.md` | `verdade.py` | `resultado-verdade.json` |
| 9–11 | Does a computed answer cross? (inconclusive) | `preregistro-oposto.md`, `-meio.md`, `-capital.md` | `oposto.py`, `meio.py`, `capital.py` | `resultado-oposto*.json`, … |
| 12a | Sycophancy, inside vs outside (inconclusive) | `preregistro-eco.md` | `eco.py`, `figuras_eco.py` | `resultado-eco.json` |
| 1–7 | Shape inside Gemma (solids, torus, cycles, distance) | `preregistro.md`, `-toro`, `-ciclo`, `-subespaco`, `-sombras`, `-distancia`, `-linguas` | matching `.py` | matching `resultado-*.json` |

Tests 14 and 15 (`crenca`, `conta`) were run after the paper and are not reported in it.

Every pre-registration was committed before measuring, and every method was first checked on synthetic data with a known answer (`validacao-*.txt`).

## Data

- Inputs: word and sentence lists (`palavras-ponte.json`, `frases-verdade.json`, `itens-*.json`, `paises-capitais.json`, `corpus-*.{json,tsv}`) and the public-domain Project Gutenberg books in `dados/gutenberg/`.
- Model activations are cached by the scripts in `dados/<test>/` (several GB, not included); each script recreates them from the open models on Hugging Face (`google/gemma-2-2b`, `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-1.5B-Instruct`, `EleutherAI/pythia-*`).

## Running

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd pesquisas/geometria-platonica
../../.venv/bin/python ponte.py   # see each script's header and pre-registration for its steps
```
Gemma 2 requires accepting its licence on Hugging Face. Runs were done on a laptop (Apple silicon, CPU/MPS).
