# Datafox Paper

Single-column LaTeX systems paper documenting the design, adaptive dense representations,
empirical evaluation, and correctness verification of `datafox` (`v0.3.0`):

- **`datafox.tex` → `datafox.pdf`** (<https://datafox.leostera.dev/paper.pdf>)
  *Datafox: Fast, Streaming, Embeddable Datalog in Safe Rust via Adaptive Dense Representations*

## Citing this work

If you use Datafox in research, talks, benchmarks, or derivative tools, please cite the paper below (also available via GitHub's **Cite this repository** button in [`CITATION.cff`](../CITATION.cff)):

```bibtex
@misc{ostera2026datafox,
  author       = {Leandro Ostera},
  title        = {Datafox: Fast, Streaming, Embeddable Datalog in Safe Rust via Adaptive Dense Representations},
  howpublished = {Technical Report, \url{https://datafox.leostera.dev/paper.pdf}},
  year         = {2026}
}
```

## Build

```sh
brew install tectonic
tectonic -X compile datafox.tex
```

Uses standard `article` + `mathpazo` + `inconsolata` and compiles cleanly with `tectonic` or `pdflatex` + `bibtex`.
