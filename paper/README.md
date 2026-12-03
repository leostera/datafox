# Datafox Papers

Two companion single-column LaTeX papers:

1. **`datafox.tex` → `datafox.pdf`** (<https://datafox.leostera.dev/paper.pdf>)
   *Datafox: Fast, Streaming, Embeddable Datalog in Safe Rust via Adaptive Dense Representations* — systems paper covering the architecture, embedding model (`FactStore`, async `Storage`, `NumberedFactsBuilder`, `Layered`), unboxed 31-bit / 64-shard stackable dictionaries, parallel TSV loading, vectorized batch pipelines, range-partitioned counts, full 7-engine M1 Ultra benchmarks, SemGuard evaluation, Soufflé differential oracle + fuzzing, and GPU backend outlook.

2. **`adaptive-dense-datalog.tex` → `adaptive-dense-datalog.pdf`** (<https://datafox.leostera.dev/adaptive-dense.pdf>)
   *Origin-Guided Adaptive Representations and Pass-Through Word-OR Lifting for Unannotated Datalog* — formal companion short paper proving column-origin soundness, semantic equivalence of syntactic pass-through word-OR lifting and `changed_columns` delta pruning, round-boundary lazy promotion invariant preservation, and amortized memory/work bounds.

## Citing this work

If you use Datafox or its adaptive dense representation techniques in research, talks, benchmarks, or derivative tools, please cite the relevant paper below (also available via GitHub's **Cite this repository** button in [`CITATION.cff`](../CITATION.cff)):

```bibtex
@misc{ostera2026datafox,
  author       = {Leandro Ostera},
  title        = {Datafox: Fast, Streaming, Embeddable Datalog in Safe Rust via Adaptive Dense Representations},
  howpublished = {Technical Report, \url{https://datafox.leostera.dev/paper.pdf}},
  year         = {2026}
}

@misc{ostera2026adaptivedense,
  author       = {Leandro Ostera},
  title        = {Origin-Guided Adaptive Representations and Pass-Through Word-OR Lifting for Unannotated Datalog},
  howpublished = {Technical Report, \url{https://datafox.leostera.dev/adaptive-dense.pdf}},
  year         = {2026}
}
```

## Build

```sh
brew install tectonic
tectonic -X compile datafox.tex
tectonic -X compile adaptive-dense-datalog.tex
```

Both documents use standard `article` + `mathpazo` + `inconsolata` and compile cleanly with `tectonic` or `pdflatex` + `bibtex`.
