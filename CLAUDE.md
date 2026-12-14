# Notatki dla Claude Code

- Język rozmowy z autorem: polski, zwracać się po imieniu: Marcin.
- Autor prosi o commitowanie bezpośrednio na `main` (bez PR i review).
- `evaluate()` porównuje LSTM z prognozą naiwną „następna cena = ostatnia”; stosunek RMSE model/naiwna < 1 oznacza,
  że model wnosi coś ponad błądzenie losowe. Skaler dopasowywany wyłącznie na części uczącej.
- Kontekst: w eksperymencie dla WIG20 (repo `doktorat`, `analiza_zmiennosci/siec_neuronowa.py`, krok 7) sieci neuronowe
  nie przewidziały kierunku lepiej od zera; jedyny użyteczny wynik to prognoza zmienności na 5 sesji (model liniowy).
- Modele w `models/` są wytrenowane starszą wersją (skaler na całej serii) — przy ponownym treningu zostaną nadpisane.
