# ADReverse

English | [Polski](#wersja-polska)

## English

A Julia library implementing reverse-mode automatic differentiation and tools for building and training neural networks from scratch. The `Value` type carries data, gradients and a backward closure; gradients propagate through the computation graph built during the forward pass. Implemented layers: Dense, Conv1D, MaxPool1D, Embedding, Flatten. Optimizers: SGD and Adam. Losses: binary cross-entropy and SSE. The package includes unit tests (tensor dimensions, forward/backward pass) and a CNN notebook for sentiment classification on text data.

Context: academic project (Warsaw University of Technology, Faculty of Electrical Engineering); the accompanying paper compares ADReverse with Flux and PyTorch.

Technologies: Julia (dependencies: LinearAlgebra, NPZ).

Structure:
- `src/` — library code (`reversediff.jl`, `Network.jl`, `Adam.jl`, `layers/`)
- `test/` — unit tests (`dimension_tests.jl`, `forward_backward_tests.jl`)
- `CNN_notebook.ipynb` — CNN training example on sentiment data

Run: activate the Julia environment defined by `Project.toml` / `Manifest.toml`, install dependencies with `Pkg.instantiate()`, then `using ADReverse`. Test scripts can be executed directly with Julia.

External data: the notebook expects a prepared sentiment dataset in JLD2 format (`data/imdb_dataset_prepared.jld2`), which is not part of the repository.

---

## Wersja polska

Biblioteka w języku Julia implementująca od zera reverse-mode automatic differentiation oraz narzędzia do budowania i trenowania sieci neuronowych. Typ `Value` przenosi dane, gradienty oraz funkcję backward; gradienty propagują się przez graf obliczeń budowany podczas forwarda. Zaimplementowane warstwy: Dense, Conv1D, MaxPool1D, Embedding, Flatten. Optymalizatory: SGD i Adam. Funkcje straty: binary cross-entropy i SSE. Pakiet zawiera testy jednostkowe (wdyme tensorów, przebieg forward/backward) oraz notebook z siecią CNN uczoną na danych sentymentalnych.

Kontekst: projekt akademicki (Politechnika Warszawska, Wydział Elektrotechniki i Automatyki); towarzysząca mu praca porównuje ADReverse z Flux i PyTorch.

Technologie: Julia (zależności: LinearAlgebra, NPZ).

Struktura:
- `src/` — kod biblioteki (`reversediff.jl`, `Network.jl`, `Adam.jl`, `layers/`)
- `test/` — testy jednostkowe (`dimension_tests.jl`, `forward_backward_tests.jl`)
- `CNN_notebook.ipynb` — przykład trenowania CNN na danych sentymentalnych

Uruchomienie: aktywuj środowisko Julia zdefiniowane przez `Project.toml` / `Manifest.toml`, zainstaluj zależności poleceniem `Pkg.instantiate()`, następnie `using ADReverse`. Skrypty testowe można wykonać bezpośrednio w Julii.

Dane zewnętrzne: notebook oczekuje przygotowanego zbioru danych sentymentalnych w formacie JLD2 (`data/imdb_dataset_prepared.jld2`), który nie jest częścią repozytorium.
