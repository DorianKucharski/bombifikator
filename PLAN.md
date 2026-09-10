# Bombardier: podmiana ludzi na postacie z uniwersum Kapitana Bomby

## Context

Katalog `/home/dorian/github/bombardier` jest pusty, nie ma repozytorium git. Budujemy od zera.

Cel: pipeline, ktory bierze prawdziwe zdjecie, wykrywa na nim wszystkie osoby i podmienia kazda z nich na postac
z uniwersum Kapitana Bomby, zachowujac kompozycje oryginalu (tlo, poza, oswietlenie, liczba osob). Dobor postaci
do osoby jest automatyczny, na podstawie opisu wygenerowanego przez VLM.

Ustalenia z rozmowy:
- sprzet lokalny: GPU 8-16GB, wiec trening idzie do chmury (RunPod/Vast, A100 80GB), inferencja lokalnie na 4-bit
- brak materialu zrodlowego lokalnie, wszystko trzeba pozyskac z sieci
- klucze dostepne: Anthropic API, Hugging Face token
- czas nie jest ograniczeniem, liczy sie jakosc wyniku

Sprostowanie zalozenia z pytania: nie trenujemy modelu od zera. Trenujemy LoRA na gotowym modelu edycji obrazu,
i to dopiero po zmierzeniu, ile daje wariant bez treningu.

### Kwestia prawna, raz i bez powtarzania

Kapitan Bomba to wlasnosc Bartosza Walaszka. Scraping klatek, trening LoRA i generowanie obrazow do uzytku
prywatnego to obszar dozwolonego uzytku i badan. Publikacja wag LoRA, udostepnienie modelu lub jakiekolwiek
zastosowanie komercyjne to osobna decyzja, ktorej ten plan nie obejmuje. Repo dostaje `LICENSE` z jasnym
zapisem "kod MIT, dane i wagi nie sa dystrybuowane".

Pobieranie z YouTube Premium i CDA Premium lamie regulaminy tych serwisow. Plan celuje w oficjalny kanal
YouTube Kapitana Bomby, gdzie odcinki sa publicznie dostepne, wiec Premium nie jest potrzebne.

## Architektura

Monorepo w Pythonie, uklad zgodny z konwencja z `~/.claude/CLAUDE.md` (sharedkernel + pakiety, TOML na
konfiguracje, `from_config_provider`, frozen dataclasses, `unittest`).

```
bombardier/
  sharedkernel/
    config_provider.py
    logger.py
    clients/
      anthropic_client.py
      huggingface_client.py
    utils/
      image_io.py
      paths.py
  codex/                      etap 0: slownik uniwersum
  harvester/                  etap 1: klatki z odcinkow
  reference_builder/          etap 2: karty referencyjne postaci
  transform/                  etap 3: pipeline podmiany
  training/                   etap 4: LoRA
  cli/                        etap 5: entrypoint
  config/
    config.toml
    .env.example
  tests/                      lustrzane odbicie drzewa zrodel
  data/                       gitignored
```

Podzial na etapy jest jednoczesnie kolejnoscia realizacji. Kazdy etap ma wlasny artefakt na dysku i da sie go
uruchomic w izolacji, bez przeliczania poprzednich.

---

## Etap 0: `codex` — slownik uniwersum

To jest ta czesc, o ktora pytasz wprost. Slownik jest fundamentem, bo z niego korzystaja etapy 2, 3 i 4.

**Zrodla, w kolejnosci zaufania:**
1. `bombaversearchive.fandom.com/pl` przez MediaWiki API (`/api.php?action=query&list=allpages`,
   potem `action=parse` na kazdej stronie). Fandom ma tez `Special:Export` dla zrzutu XML calej przestrzeni nazw.
2. `nonsa.pl/wiki/Kapitan_Bomba` (Nonsensopedia, tez MediaWiki API)
3. `kapitan-bomba-wiki.netlify.app` (sekcje "Bohaterowie" i "Rasy")
4. `pl.wikipedia.org/wiki/Kapitan_Bomba` (kanon nazw i odcinkow)

WebFetch zwraca na Fandomie HTTP 402 przez proxy, wiec scraper uzywa `httpx` bezposrednio z ustawionym
User-Agent i rate limitem 1 req/s.

**Model danych** (`codex/character_models.py`, frozen dataclasses):

```
Character:
  slug            kurvinox
  canonical_name  Kurvinox
  aliases         [Kurwinox, Kurwinoks]
  species         Species
  sex             MALE | FEMALE | NONBINARY | UNKNOWN
  appearance      AppearanceTraits
  role_tags       [zolnierz, kosmita, antagonista]
  source_urls     [...]
  reference_images [Path]

AppearanceTraits:
  build           HUMANOID | REPTILIAN | BLOB | MECHANICAL
  height_meters   float | None
  skin            opis tekstowy
  distinguishing  [luski, dlugi ogon, mundur]
  palette         [hex]
```

**Przeplyw:** `codex/wiki_scraper.py` sciaga surowy wikitekst do `data/codex/raw/`, potem
`codex/character_extractor.py` przepuszcza kazda strone przez Claude (structured output na schemat `Character`)
i zapisuje `data/codex/characters/<slug>.toml`. Surowy tekst zostaje na dysku, wiec ponowna ekstrakcja przy
zmianie schematu nie wymaga ponownego scrapingu.

**Kuracja reczna jest obowiazkowa.** Wiki fanowskie sa niekompletne i sprzeczne. Po automatycznym przebiegu
przegladasz wygenerowane TOML-e i poprawiasz. `codex/codex_validator.py` sprawdza kompletnosc pol i zglasza braki.

**Docelowa skala:** 30-60 postaci z pelnymi kartami. Nie kazda wzmianka w serialu to postac warta wpisu.

**Matcher:** `codex/character_matcher.py` przyjmuje opis osoby ze zdjecia (`PersonDescription`) i zwraca
ranking postaci. Implementacja: embedding opisu i embedding karty postaci przez `sentence-transformers`
(model wielojezyczny), cosine similarity, plus twarde filtry na `sex` i grupe wiekowa. Bez uczenia, czysta
heurystyka, deterministyczna przy tym samym wejsciu.

---

## Etap 1: `harvester` — klatki z odcinkow

1. `harvester/episode_downloader.py`: `yt-dlp` na oficjalny kanal, lista odcinkow z `config/episodes.toml`,
   zapis do `data/episodes/`. Pobrane pliki wideo nie trafiaja do repo.
2. `harvester/scene_splitter.py`: `PySceneDetect` (`ContentDetector`) wyciaga po jednej reprezentatywnej
   klatce na ujecie. Serial jest animowany i statyczny, wiec detekcja ujec daje duzo lepszy stosunek
   sygnalu do szumu niz sampling co N sekund.
3. `harvester/frame_filter.py`: odrzuca klatki bez postaci, przeciemnione, rozmyte (wariancja Laplacjanu),
   napisy i plansze.

Wynik: `data/frames/<episode>/<shot_id>.png` plus manifest TOML z timestampami.

---

## Etap 2: `reference_builder` — karty referencyjne postaci

Kazda postac ze slownika potrzebuje zestawu czystych obrazow referencyjnych. To one ida do modelu edycji
jako obraz wzorcowy w etapie 3, i one sa datasetem w etapie 4.

1. `reference_builder/character_clusterer.py`: embeddingi DINOv2 na wykadrowanych postaciach
   (detekcja `GroundingDINO` promptem "cartoon character"), klastrowanie HDBSCAN.
2. `reference_builder/cluster_labeler.py`: dla kazdego klastra Claude dostaje siatke 9 klatek i liste postaci
   ze slownika, zwraca slug albo `UNKNOWN`. Klastry `UNKNOWN` ida do reki.
3. `reference_builder/reference_selector.py`: z klastra wybiera 10-20 klatek maksymalizujacych roznorodnosc
   pozy i ujecia (greedy max-min distance na embeddingach), tlo usuwane przez `rembg`.

Wynik: `data/references/<slug>/*.png` + `data/references/<slug>/manifest.toml`.

Tu jest najwieksze ryzyko harmonogramu: postacie epizodyczne moga nie miec 10 dobrych klatek. Slownik
oznacza takie postacie flaga `reference_coverage: THIN` i etap 3 ich nie uzywa.

---

## Etap 3: `transform` — pipeline podmiany (bez treningu)

Wariant zero-shot budujemy pierwszy i traktujemy jako baseline. Jest szansa, ze wystarczy.

```
zdjecie
  -> person_detector.py        YOLO11-seg, maski instancji dla kazdej osoby
  -> person_describer.py       Claude opisuje kazda osobe: plec, wiek, budowa, ubior, poza, kierunek patrzenia
  -> character_matcher.py      (z etapu 0) dobor postaci, bez powtorzen w obrebie zdjecia
  -> mask_dilator.py           poszerzenie maski, bo postacie Bomby maja inne proporcje niz ludzie
  -> character_inpainter.py    Qwen-Image-Edit 2509, tryb multi-image: zdjecie + referencja postaci + maska
  -> composite.py              zlozenie warstw, korekta kolorystyczna do oryginalu
```

**Dlaczego Qwen-Image-Edit 2509, a nie FLUX.1 Kontext:** 2509 ma natywne wejscie wieloobrazowe w wariancie
"osoba + osoba" i wbudowany ControlNet (depth, edges, keypoints), czyli dokladnie to, czego potrzeba przy
zachowaniu pozy. Kontext jest szybszy i lepiej trzyma tozsamosc twarzy, ale tozsamosc oryginalnej twarzy
jest tu akurat rzecza, ktora chcemy zniszczyc.

**Inferencja lokalna na 8-16GB:** Nunchaku SVDQuant INT4 (NVFP4 jesli GPU jest z serii 50). Redukcja pamieci
ok. 3.5x wzgledem FP16, wiec 12B model wchodzi na 12GB. Wariant awaryjny: ten sam graf ComfyUI na wynajetej
maszynie.

Osoby przetwarzane sa pojedynczo, sekwencyjnie, kazda na wlasnej masce. Zdjecie z 6 osobami to 6 przebiegow,
a nie jeden prompt liczacy do szesciu.

**Punkt decyzyjny:** 30 zdjec testowych, ocena reczna w skali 1-5 na trzech osiach (rozpoznawalnosc postaci,
zachowanie kompozycji, spojnosc wizualna). Srednia ponizej 3.5 na ktorejkolwiek osi otwiera etap 4.

---

## Etap 4: `training` — LoRA

Wchodzi tylko jesli etap 3 nie dowozi. Dwa niezalezne LoRA, trenowane osobno:

**LoRA A, styl:** uczy modelu kreski Walaszka (plaskie cieniowanie, obrys, paleta). Dataset: 300-800 klatek
z etapu 1, captiony generowane przez Claude. To jest latwiejszy i tanszy trening, robimy go pierwszy.

**LoRA B, tozsamosc postaci:** uczy konkretnych postaci pod tokenem (`bmb_kurvinox`). Dataset: karty
referencyjne z etapu 2, minimum 15 obrazow na postac, tylko postacie bez flagi `THIN`.

Narzedzie: `ai-toolkit` (Ostris), bo obsluguje zarowno Qwen Image jak i FLUX. Konfiguracja treningu w
`training/configs/*.yaml`, wersjonowana w repo. Sprzet: RunPod A100 80GB, ok. $1.5-2/h, jeden przebieg
4-8h, czyli rzad $15 za eksperyment. Skrypt `training/runpod_launcher.py` synchronizuje dataset przez
`rclone`, odpala trening i sciaga wagi.

Wagi trafiaja do `data/loras/`, poza gita.

---

## Etap 5: `cli` — entrypoint

```
bombardier codex build                    scraping + ekstrakcja + walidacja slownika
bombardier codex list --coverage full     przeglad postaci
bombardier harvest --episodes all         pobranie i pociecie odcinkow
bombardier references build               klastrowanie i wybor referencji
bombardier transform IMG --out OUT        podmiana postaci na zdjeciu
bombardier transform IMG --seed 42        powtarzalny wynik
bombardier eval --set data/eval           przebieg po zestawie testowym
```

`main.py` jako entrypoint, `runner.py` jako orkiestracja, konfiguracja przez `from_config_provider`,
kolejnosc rozwiazywania: zmienna srodowiskowa, potem TOML, potem default. Brakujaca wartosc wymagana
podnosi `ValueError` z nazwa zmiennej i klucza.

---

## Pliki krytyczne

| Plik | Rola |
|---|---|
| `codex/character_models.py` | schemat `Character`, fundament calego systemu |
| `codex/character_matcher.py` | heurystyka osoba -> postac, serce automatycznego mapowania |
| `config/config.toml` | zrodla wiki, lista odcinkow, progi filtrow, sciezki modeli |
| `transform/character_inpainter.py` | integracja z Qwen-Image-Edit, jedyne miejsce dotykajace modelu |
| `sharedkernel/clients/anthropic_client.py` | jedyne wyjscie na Claude API, z redakcja i limitem |
| `training/configs/style_lora.yaml` | konfiguracja treningu, wersjonowana |

## Zaleznosci do zainstalowania

`httpx`, `yt-dlp`, `scenedetect`, `opencv-python`, `ultralytics`, `rembg`, `hdbscan`,
`sentence-transformers`, `transformers`, `diffusers`, `nunchaku`, `anthropic`, `tomli-w`, `typer`.
Do treningu, tylko w chmurze: `ai-toolkit`.

## Weryfikacja

1. `python -m unittest discover tests` — testy jednostkowe, w tym: parser wikitekstu na zapisanej probce,
   matcher zwracajacy meska postac dla meskiego opisu, `from_config_provider` podnoszacy `ValueError`
   przy braku klucza, `frame_filter` odrzucajacy zapisana czarna klatke.
2. `bombardier codex build` i reczny przeglad `data/codex/characters/` — czy Kurvinox ma poprawnie
   `species: KURVINOX`, `build: REPTILIAN`, wzrost 2m.
3. `bombardier harvest --episodes 1` na jednym odcinku, sprawdzenie liczby ujec i jakosci klatek.
4. `bombardier transform` na trzech zdjeciach o rosnacej trudnosci: jedna osoba portret, dwie osoby
   pelna postac, grupa 5+ osob. Ocena wizualna wzgledem oryginalu.
5. Zestaw ewaluacyjny 30 zdjec z recznymi ocenami w `data/eval/scores.toml`, przebieg przed i po
   ewentualnym LoRA, porownanie srednich.

## Kolejnosc realizacji

Etapy sa sekwencyjne, ale etap 0 mozna doprowadzic do konca i ocenic zanim ruszy cokolwiek innego.
Proponuje zaczac wylacznie od etapu 0 i pokazac Ci gotowy slownik, zanim zainwestujemy w harvest i modele.

---

## Stan realizacji, 2026-09-10

Etapy 0, 1, 2 i 3 zrobione i uruchomione. Etap 4 w toku: tozsamosc idzie z LoRA na postac,
nie z jednej LoRA na cala obsade. Dwie postacie gotowe: Kapitan Bomba (token `klombu`)
i Torpeda (token `tuvvel`), obie rank 32, 2000 krokow, wybrany krok 1400.

Co sie zmienilo wzgledem tego planu:
- Plyte tla robi LaMa sterowana maska osob, nie Qwen-Image-Edit. Nunchaku i model Edit-2509
  wypadly z projektu, `transform/character_inpainter.py` z tabeli plikow krytycznych nie istnieje,
  jego role pelnia `transform/lama_inpainter.py`, `transform/background_plate.py`
  i `transform/qwen_painter.py`.
- Matcher na `sentence-transformers` wyleciał, wybor postaci robi Claude w tym samym wywolaniu,
  w ktorym opisuje osobe. Zaleznosci `sentence-transformers` i `hdbscan` nie ma, klastrowanie
  idzie przez `scikit-learn`.
- `training/configs/style_lora.yaml` nie powstal, obowiazuje `training/configs/single_character_lora.yaml`
  jako szablon z podstawianym tokenem, nazwa przebiegu i katalogiem zbioru.
- Zestaw ewaluacyjny 30 zdjec z `data/eval/scores.toml` nie powstal. Ocena idzie na siedmiu zdjeciach
  z `data/input` i na probkach treningowych.

Biezacy stan, kolejne kroki i wszystkie slepe zaulki opisuje `CLAUDE.md` w repozytorium,
sekcje "Stan na ...". Ten plik zostaje jako zapis pierwotnego zamiaru.
