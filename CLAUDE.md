# Bombifikator

Pipeline zamieniający ludzi na zdjęciach na postacie z uniwersum Kapitana Bomby.
Wejście: prawdziwe zdjęcie. Wyjście: to samo zdjęcie z każdą osobą podmienioną na postać z serialu,
przy zachowaniu kompozycji (tło, poza, oświetlenie, liczba osób).

Plan całości: `PLAN.md` (zatwierdzony 2026-08-16, na końcu sekcja ze stanem realizacji).

## Ustalenia (nie pytaj o nie ponownie)

- GPU lokalnie 8-16 GB. Trening LoRA idzie do chmury (RunPod A100 80GB, ~$1.5-2/h), inferencja też na podzie,
  bo malowanie postaci potrzebuje transformera Qwen-Image w bf16.
- Dobór postaci do osoby jest automatyczny: VLM opisuje osobę, matcher wybiera postać ze słownika.
- Priorytet: zachowanie kompozycji oryginału, nie globalny restyling na kreskę Walaszka.
- Dostępne klucze: Anthropic API, Hugging Face. Klucz Anthropic NIE jest jeszcze ustawiony w środowisku.
- Czas realizacji nie jest ograniczeniem, liczy się jakość.
- Materiału źródłowego nie ma lokalnie, wszystko trzeba pozyskać z sieci.
- Kwestia prawna spisana w `LICENSE`: kod MIT, dane i wagi nie są dystrybuowane, użytek prywatny.

## Szlifowanie `depict`, 2026-10-19, tu wracamy

Najlepszy wynik w `data/output/matte_v1/depicted` (pasek `matte_compare`: oryginał | `depth_v4en` | `matte_v1`).

- **Malowanie od najbliższej osoby (`nearest_first`, 2026-12-30, SHI-468, SHI-469, SHI-470) odpadło
  po próbie na podzie.** Cięcie zostało. Na żadnym z 7 zdjęć żadne z dwóch ziaren nie dało wyniku
  do pokazania. Domyślnie dalej malujemy od najdalszej osoby (`farthest_first`). Szczegóły na końcu pliku.

- **Skąd proste cięcia głów (2026-12-28, SHI-320), przełącznik `rounded_headroom` sprawdzony na podzie
  (SHI-322, SHI-323) i odrzucony, zostaje domyślnie wyłączony.** Wygrywa 6 par, przegrywa 5, remisuje 3.
  Na windzie nie wygrywa w żadnym ziarnie, w kasynie na 7 i na parkingu w obu ziarnach przegrywa, a cięcie
  na celach znika najwyżej częściowo. Szczegóły w sekcjach „Proste cięcia głów” i „Wynik próby
  `rounded_headroom`” na końcu pliku.

- **Dwa przełączniki sprawdzone na podzie i odrzucone (2026-12-27, SHI-266; próba 2026-12-28, SHI-307),
  oba zostają domyślnie wyłączone.** Wynik w sekcji „Wynik wspólnej próby trzech poprawek” na końcu pliku.
  `head_area_mask` w `[transform.depth_painting]`: zamiast pasa kolumn głowy maska dostaje wypełniony
  prostokąt wokół głowy (`found_head`), szerszy o `head_side_ratio` szerokości głowy z każdej strony,
  podniesiony o `headroom_ratio` wysokości osoby i kończący się na dole głowy. Ma usunąć pionowe cięcia
  hełmów w windzie. `second_clear`: po pierwszym LaMa szukamy w obszarze czyszczenia płaskich szarych plam
  ciemniejszych o ponad 30 od prawdziwego zdjęcia wokół (progi `residue_*`) i czyścimy drugi raz tylko je.
  Plama liczy się w całości, gdy choć jej część leży blisko prawdziwego zdjęcia. Samo „płaskie i szare”
  łapało 70% maski w barze i 97% w windzie, bo tak wygląda zwykłe wypełnienie LaMa. Na zapisanych `cleared/`
  z `overlap_old_s7` teraz bar 31%, winda 4%, reszta 2–9%. Gdy plamy zajmą ponad 40% obszaru, drugiego
  czyszczenia nie ma: tak jest w kasynie (45%, cała maź pod dużą grupą). Ma usunąć szarą maź za osobą 4 w barze na 7, pewność
  niska. `cleared/` to obraz po obu przebiegach, więc `transform cleanup` dalej się zgadza, ale `depict`
  bierze gotowy `cleared/`, więc drugie czyszczenie działa tylko w nowym katalogu. Powtórka `cleanup` po
  przebiegu z `head_area_mask` potrzebuje tego samego przełącznika. Na podzie żaden nie przeszedł ślepej
  oceny na swoim zdjęciu w obu ziarnach. Włączenie do dalszych prób bez zmiany kodu: `BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_HEAD_AREA_MASK=true`,
  `BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_SECOND_CLEAR=true` albo kopia `config/config.toml` podana w `--config`.
- **Szare łaty po ostatniej postaci (2026-12-27, SHI-220).** `patch_cleanup.py` bierze tylko zmienione
  piksele w sumie masek malowania. Z brzegu zdjęcia zalewamy obszar do czarnej kreski (jasność poniżej 40,
  poszerzenie o 3 px). To chroni wnętrza hełmów. Szukamy spójnych plam od 2500 px z odchyleniem jasności
  poniżej 6 w oknie 9×9, jasnością 55–210, średnią od 70 i rozstępem kanałów poniżej 44. Odrzucamy plamę,
  gdy co najmniej 62% brzegu leży do 13 px od kreski. Dla czystej szarości (średni rozstęp do 2) próg
  spada do 33%, bo inaczej znikają części hełmów. Dla zabarwionej szarości od 150 rośnie do 85%, żeby
  złapać wąskie pasy w windzie. Plama rośnie do 9 px w obrębie tych samych szarości. Wraca tam `cleared/`
  z miękkim brzegiem. LaMa na gotowym obrazie przedłużała łatę w windzie i jasną plamę w barze.
- **Obwódka po wklejeniu (SHI-260).** Rozmycie do środka zostawiało jasną nitkę przy ręce. Teraz
  szukamy też ciemniejszych, mniej równych resztek. Po erozji o 3 px ponad połowa spójnego obszaru
  musi już należeć do łaty, a średnia jasność musi być między 55 a 150. Stąd znika skośny pas obok
  turbanu w barze na 7. Wypełnienie sięga jeszcze 6 px do kreski (poniżej 20) lub bieli (od 225),
  z rozmyciem 5×5. Na brzegu dopuszczamy kolor słabszy niż w tle. Z planem uwzględniamy też 7 px
  rozmycia maski z malowania. W windzie na 42 znika niebieska końcówka rękawa, poręcz urywa się
  już w `cleared/`. Na 7 oliwkowy klin między hełmem i mundurem to w dużej części samo tło poza
  maską. W pikselu (370, 320) oba obrazy mają ten sam kolor. Paski po poprawce w `cleanup_v2/compare`.
- **Próba na ziarnach 42 i 7.** W windzie wraca ściana między postaciami, zostają cięcia hełmów.
  W barze na 42 znika część plamy nad stołem, na 7 pas przy prawej ręce i plama przy ścianie. Duch
  pod lampą ma hełm i rękę, tego nie ruszamy. W kasynie na 42 zamiast płyty widać kawałek tła i maź
  z `cleared/`, cięcie turbanu i kawałek brody zostają. Na 7 różnica tylko przy prawej krawędzi.
  Grupa, parking, kuchnia i auto na obu ziarnach identyczne piksel w piksel.
  Paski w `data/output/cleanup_v1/compare`. Kasyno i parking z `overlap_step1_new_s{42,7}`, maski,
  tło i reszta zdjęć z `overlap_old_s{42,7}`. Powtórka bez GPU na gotowych wynikach:
  `python -m cli.main transform cleanup KATALOG_DEPICT NOWY_KATALOG`. Z planem odtwarza zapas masek,
  bez planu bierze same sylwetki. Wyniki w `NOWY_KATALOG/depicted`. Progi w `[transform.cleanup]`.


- **Wspólne piksele należą do bliższej osoby (2026-12-27, SHI-169).** `owned_by_nearer` w
  `depth_painting.py`: gdy dwie sylwetki zajmują ten sam piksel, dalsza osoba go traci, zanim powstanie jej
  maska. Na siedmiu zdjęciach tylko w kasynie dwie sylwetki dzielą prawdziwy obszar: sylwetka blondyna od
  tyłu (osoba 2) miała całą twarz brodacza (osoba 0), 15% swojej maski. Stąd też jego zła poza w `plan.toml`
  („looking up, smiling, facing the camera”): describer dostaje wycinek ramki, a ramka obejmuje obu.
  Na pozostałych zdjęciach zmiana to najwyżej 1,5% maski na stykach konturów, jednoosobowe bez zmian.
  Ślepe porównanie (SHI-174, kasyno, ten sam pod): ziarno 42 remis, ziarno 7 lepiej, zdjęcie kontrolne
  bajt w bajt. Wyniki: `data/output/overlap_step1_{old,new}_{s42,s7}`, sondy w `overlap_probe`.
- **Przycinanie zapasu na dalszej osobie odpadło** (SHI-169, `overlap_{old,new}_{s42,s7}`, SHI-171).
  Wzrost i zapas na hełm bliższej osoby zatrzymywały się na sylwetce dalszej. Pas na torsie w windzie
  się zwęził, ale hełmy i turbany wychodziły ścięte na płasko z ciemną plamą przy krawędzi. Projektant
  wolał stary kod 5 razy, nowy 3, 2 remisy.
- **Co dalej z kasynem.** Pionowe cięcie przez turban i szaro-zielona maź zostają: maź to wypełnienie
  LaMa w `cleared/` pod dużą grupą, model ją przedłuża w niezamalowanej części maski. Zła poza osoby 2
  zostaje, bo `owned_by_nearer` działa tylko w `depict`. Trzeba by rozdzielić sylwetki już w `encode`
  i opisać osobę od nowa. Szum: na tych samych maskach sześć starych
  przebiegów dawało te same błędy masek, a łaty z malowania i ubytki BiRefNet raz są, raz nie.

- **Resztki maski wracają do tła (2026-10-20).** Po namalowaniu każdej osoby BiRefNet (`rembg`,
  `birefnet-general`, na CPU, bo obok Qwena nie ma miejsca) wycina postać z okna, a `matted` zostawia z maski
  tylko wycięcie. Reszta maski zostaje taka, jak była przed tą osobą: wyczyszczone zdjęcie albo dalsza postać.
  Gdy wycięcie pokrywa mniej niż `min_matte_coverage` (0,4) maski, zostaje cała maska. W windzie znikła szara
  plama po plecaku, w kasynie trawa pod ręką Sułtana, w aucie brązowa ściana obok hełmu. Zielona łata nad
  turbanem zostaje, bo płaską maź z kreskówki BiRefNet bierze za obiekt. Sondy: `segment_probe` (GroundingDINO
  plus SAM, rozpada się na części i myli postacie w zbliżeniach) i `matte_probe` (`u2net` i `isnet-anime`
  zjadają postacie). Koszt: `depict` trwa ok. godziny zamiast 20 minut, BiRefNet na CPU.

Poprzedni najlepszy w `data/output/depth_v4en/depicted`. Paski: `english_compare` (oryginał | `depth_v3` |
`depth_v4en`), `seeds_compare` (ziarno 42 | 7). Sondy pośrednie w `cleared_v1` do `cleared_v5` (zawsze
oryginał | `depth_v2` | wariant) i `cleared_v3/debug_*.jpg` (maska zielona, sylwetka czerwona, głowa niebieska).

- **Ludzie znikają z kontekstu przed malowaniem.** `depict` najpierw zapisuje `cleared/<foto>.png`: LaMa
  wymazuje wszystkie malowane osoby (sylwetka poszerzona o `clear_growth_ratio` 0,03), i dopiero na tym
  maluje postacie. Model nie widzi już obok prawdziwych twarzy, palców ani włosów. W aucie zniknęła brązowa
  ściana nad Sułtanem.
- **Zapas na hełm tylko nad samą głową.** Maska miała kopię całej sylwetki podniesioną o 0,1, przez
  poszerzony pas głowy, więc barki lądowały obok głowy i model malował tam ciemne ludzkie tło. To był
  cień w kuchni. Teraz `paint_mask` podnosi tylko kolumny prostokąta głowy (`found_head`).
- **Okno w 1328 px** (`[transform.depth_painting] render_pixels`, osobno od `rendering.render_pixels`
  starego `paint`). Przy 1024 duże zbliżenia wychodziły w plamach. Przy 1328 zdjęcie grupowe jest czyste
  na obu ziarnach, w windzie dolny blondyn ma hełm i mundur, w aucie zamiast beżowej plamy jest mundur.
- **Poza i kierunek idą po angielsku.** Describer pisał je po polsku, a trafiają prosto do promptu
  obrazu. Encoder ich nie rozumiał, a na jednym ziarnie model napisał na mundurze „Pochylona”. Schemat
  każe teraz pisać pozę po angielsku, a `facing` to enum (`FACING_DIRECTIONS`). Stary plan przetłumaczony
  ręcznie (`data/pod_scripts/english_poses.json`, `english_plan.py`), przy nowym `encode` zrobi to Claude.
  Na tym samym ziarnie kasyno wyraźnie lepsze (Sułtan bez żółtej mazi), winda spójniejsza.
- **Sędzia odpadł.** Qwen2.5-VL z wag text encodera Qwen-Image (`judge_probe.py`, P(Yes) na pytanie
  o czystość postaci) dawał 0,05-0,5 bez związku z jakością, kuchnię z cieniem ocenił wyżej niż czystą.
  Wybieranie najlepszego z kilku ziaren tym sędzią nie ma sensu.
- <a name="szersza-maska"></a>**Szersza maska (0,04) nie pomaga**, poza ręką selfie w aucie psuje grupę i bar.
- **Co zostaje.** Pionowe cięcia, gdzie bliższa osoba zasłania dalszą postać (winda, góra), w kasynie
  Bomba za Sułtanem w kawałkach, wynik dalej mocno zależy od ziarna.
- **Warianty na `depth_v4en`, żaden nie wygrał** (paski: `variants_compare`, `layered_compare`,
  `hands_compare`, skrypt `data/pod_scripts/run_variants.sh` podmienia jedną linię konfiguracji).
  `context_ratio` 0,35 poprawia kuchnię i parking, psuje windę, bar i kasyno. `true_cfg_scale` 5 daje
  prawie to samo co 4. Prompt bez „empty hands” (`hands_plan.py`): kuchnia i parking bez zmian, w barze
  broda na pół twarzy. 60 kroków zamiast 40 (`steps_compare`): półtora raza dłużej, kasyno gorsze,
  reszta prawie bez zmian. Każda zmiana przestawia szum, więc różnice są w skali rozrzutu ziaren.
- **Skąd cięcia** (`mask_overlay`, kontury masek w kolejności malowania): maska bliższej osoby jest większa
  od postaci, którą model w niej rysuje, a resztę maski LoRA wypełnia płaską mazią (szara plama po plecaku
  w windzie, zielona łata nad turbanem w kasynie) albo ucina nią dalszą postać.
- <a name="osobne-warstwy"></a>**Malowanie warstwami odpadło** (`layered_probe.py`, `layered_v1`): każda postać osobno na wyczyszczonym
  zdjęciu, dalsze z maską sięgającą pod bliższe osoby, wycięcie `rembg` i składanie od najdalszej. Cięć
  w windzie mniej, ale `rembg` zostawia maź jako część postaci, a Sułtan w barze wyszedł gorzej.

## Malowanie postaci prosto w zdjęcie z głębią, 2026-10-17

Wynik w `data/output/depth_v1/depicted`, paski porównawcze (oryginał | `cut_v8/scenes` | nowy) w
`depth_v1/compare`. Sondy w `data/output/depth_probe` i `depth_probe2`.

- **Nowy etap `transform depict INPUT OUT` zastępuje naklejki** (`paint` + `composite` + `scene`).
  Maluje każdą osobę od najdalszej (mediana dysparycji pod maską) prosto w oryginalne zdjęcie:
  Qwen-Image z LoRA postaci plus `InstantX/Qwen-Image-ControlNet-Union` na mapie głębi okna.
  Inpainting jest ręczny (`QwenDepthPainter`): poza maską latenty co krok wracają do zaszumionego
  oryginału (`scale_noise`), tak jak w `QwenImageInpaintPipeline`. Parametry w `[transform.depth_painting]`.
- **Głębia tylko na początku i słabiej:** skala 0,6, `guidance_end` 0,5. Przy 1,0 wracały ludzkie głowy
  i fotorealistyczne twarze, przy 0,6 na całym przebiegu głowy były zgniatane do ludzkiego kształtu,
  przy 0,4 ciała się rozpadały. Głębia w obszarze głowy (głowa z planu poszerzona o 0,4 na boki i 0,5
  w górę) jest rozmyta, żeby hełmy i turbany nie dziedziczyły ludzkiej czaszki.
- **Maska to sylwetka poszerzona o 0,015 wysokości plus kopia podniesiona o 0,1** na nakrycia głowy.
  Szersza (0,03) zostawiała ciemną aureolę człowieka.
- **Prompt ma własny styl** (`build_depth_prompt`, „flat cartoon character with heavy black outlines
  standing in a real photograph”), w planie pole `depth_prompt`. Stare plany go nie mają, `depth_v1`
  powstał z `cut_v8` skryptem `data/pod_scripts/depict_from_cut_v8.py` (przepisuje plan, koduje prompty).
  Rura w kuchni to prawdziwa rura do piwa ze zdjęcia, model ją słusznie zostawia.
- **Torpeda dostała `salmon pink hair` w `appearance`**, bez tego w scenie gubiła włosy.
- **Efekt.** Kuchnia, parking i zdjęcie grupowe wyraźnie lepsze od naklejek: postacie stoją w scenie,
  trzymają rekwizyty z oryginału, nie ma cięć ani duchów. Bar przyzwoity. Źle wychodzą zbliżenia,
  gdzie osoba zajmuje pół kadru: w aucie po brodaczu z selfie została płaska brązowa plama i Sułtan
  rozmazany, w kasynie zza Sułtana wyłazi realistyczna twarz i palec, w windzie dolny blondyn zrobił
  się samą brodą na mundurze. 27 osób maluje się w ok. 14 minut.
- **Zbliżenia malujemy bez głębi** (`depth_v2`, sonda w `data/output/closeup_probe` z paskami okno |
  maska | głębia | wynik w `<wariant>/steps`). Przy zbliżeniu mapa głębi to odcisk ludzkiej głowy, więc
  każda skala głębi oddaje człowieka (0,9 najgorzej), a twarde krawędzie mapy dają płaskie panele.
  Bez głębi (`close_up_conditioning_scale` 0) z kadrem w prompcie w aucie po raz pierwszy wychodzi Bomba,
  w kasynie znika realistyczna twarz, w windzie dolny blondyn ma głowę w hełmie.
- **Zbliżenie rozpoznaje się po głowie** (`CloseUpRule`): głowa z planu wysoka na co najmniej
  `close_up_head_ratio` (0,25) zdjęcia, a bez głowy prostokąt na `close_up_area_ratio` (0,2) zdjęcia
  i nie cała postać. Samo pole prostokąta myliło stojących w całości: kuchnia dostała gigantyczną głowę
  z pianą, parking (rozłożone ręce, szeroki prostokąt) zielone panele (`depth_v2_before_fix` na podzie).
- **Próba malowania zbliżeń w dwóch przebiegach** jest domyślnie wyłączona. W sekcji
  `[transform.depth_painting]` ustaw `two_pass_close_up = true`. Najpierw model maluje postać
  w szerszym oknie z szarym marginesem poza zdjęciem. Cel to głowa na 15% wysokości okna
  (`target_head_ratio`). Potem model dopracowuje powiększony wycinek w tej samej masce
  (`refine_strength = 0.35`, wartość 0 pomija drugi przebieg). Na podzie 2026-12-28 (SHI-307) przegrał
  w ślepej ocenie wszystkie 8 par, więc zostaje wyłączony.
- **Prompt niesie kadr** (`depth_framing`: close-up, full figure albo upper body) i mówi „inside”
  zamiast „standing”, bo ludzie siedzą i robią selfie. Rozmycie głębi głowy wchodzi teraz płynnie,
  twardy prostokąt rysował się na mapie i model malował wzdłuż niego.
- **Co zostaje.** W aucie po prawej dalej brązowa plama pod mundurem, w kasynie palec fotografa
  i zlany środek, w kuchni ciemny cień człowieka przy głowie.

## Łuk w kasynie, 2026-10-13

Wynik w `data/output/cut_v8` (z wtopieniem w `scenes/`), porównanie z `cut_v7`.

- **Łuk to wypełnienie miejsca po głowie brodacza nad turbanem Sułtana.** Sułtan po skalowaniu głową
  jest mniejszy od człowieka, więc tam zostaje resztka. Kompozyt brał ją z płyty LaMa liczonej na masce
  wszystkich czterech osób naraz, czyli prawie bez kontekstu, a Qwen przy 0,55 tylko tę szarą plamę
  wyostrzał i wychodził wygięty szary panel.
- **`composite` przepuszcza teraz LaMa drugi raz, tylko przez resztkę** (`with_residue_relaid`
  w `transform/background_fill.py`), zanim wklei postacie i zanim zadziała Qwen. Resztka graniczy już
  z prawdziwą zasłoną, kanapą i stołem, więc stół bilardowy ciągnie się do rogu Sułtana. LaMa chodzi
  tu na CPU (`residue_device`), bo obok Qwena na GPU nie ma miejsca. Cały `composite` trwał 21 minut na 7 zdjęć.
- **Efekt umiarkowany.** Wygięta krawędź znikła, stół jest ciągły, ale między zasłoną a hełmem Bomby
  dalej stoi gładka szara płaszczyzna. Prawdziwego tła za głową tam nie ma w żadnym źródle.
- **Pod był postawiony od zera** (`/root` pusty po restarcie, port 11110, klucz dalej `Personal`).
  Przebieg odtworzony z lokalnego `cut_v7` bez ponownego opisywania ludzi: skrypt
  `data/pod_scripts/restore_run.py` (razem z `run_cut_v8.sh`, który odpala całość) liczy płyty LaMa z zapisanych masek i koduje prompty z `plan.toml`, potem
  `paint`, `composite`, `scene`. Rendery wyszły takie same jak wcześniej. Tym razem ściągnięte razem
  z `renders/` i `plates/`.

## Cięcia sylwetki, 2026-10-11 wieczorem

Wynik w `data/output/cut_v6` (z wtopieniem w `scenes/`), przebiegi pośrednie `cut_v1` do `cut_v5`.

- **Postać nie jest już przycinana do sylwetki człowieka, tylko do tego, co stoi przed nim.** `encode`
  zapisuje mapę dysparycji zdjęcia w `depth/<foto>.npy` (float16). `transform/depth_occlusion.py`
  zasłania postać tam, gdzie zdjęcie jest bliżej niż człowiek o `occlusion_depth_margin` (0,1),
  z pominięciem obszarów wszystkich zamienianych osób, z otwarciem morfologicznym
  (`occlusion_opening_ratio` 0,01). Bez pliku głębi zostaje stare `within_silhouette`. Stare katalogi
  przebiegów uzupełnia skrypt ze scratchpada (`add_depth.py`), bez ponownego `encode`.
- **Poziom człowieka to 90. percentyl dysparycji pod maską (`occlusion_percentile`), nie mediana.**
  Przy medianie podłoga przed stopami była bliżej niż człowiek i zjadała stopy całym postaciom
  na zdjęciu grupowym (`cut_v5`). Cena: przy stole w barze ręce na blacie podnoszą poziom, więc
  stół zasłania siedzących trochę słabiej niż przy medianie.
- **Proste cięcia brały się z kadru renderu, nie z `rembg`.** Popiersie wychodzi szersze niż render
  i ramiona są ucięte jego krawędzią (sonda w `cut_v2/matte_probe`, `rembg` wycina czysto).
  `with_faded_cuts` wygasza alfę liniowo na `cut_fade_ratio` (0,06) od każdej krawędzi renderu,
  której postać dotyka, a od dołu tylko dla popiersia, które nie stoi na dolnej krawędzi zdjęcia.
- **Szerszy render odpadł.** 15% zapasu po bokach (`cut_v4`) zmienia cały obraz: w barze model
  dorysował deski stołu, Torpeda w kasynie zgubił hełm. Dopisek „the whole width of the body inside
  the frame” (`cut_v3`) jeszcze gorzej, słowo „frame” znowu dorysowuje ramy.
- **Co zostaje.** Prawy Bomba w barze dalej ma szary sweter w renderze; lewy Sułtan w barze ma
  brązowy blat dorysowany w renderze, który przy medianie chował stół; w prawym górnym rogu kasyna
  łuk po wypełnianiu (zob. sekcja z 13 października).
- **Głowa postaci nie wyjeżdża za kadr** (`cut_v7`). `HeadFit.left` przesuwa postać tak, żeby jej
  głowa w poziomie mieściła się w zdjęciu, nawet gdy głowa człowieka dotyka krawędzi. Torpeda w kasynie
  stoi teraz cała przy lewej krawędzi, prawy Bomba w barze też.

## Skalowanie po głowie, 2026-10-11

Wynik w `data/output/head_v2` (z wtopieniem w `scenes/`), wariant bez ograniczeń w `head_v1`, sonda
detektora w `data/output/head_probe`.

- **Głowy wykrywa GroundingDINO z promptem „a head.”** (`transform/head_locator.py`). YOLO-pose
  nie widzi postaci z kreskówki wcale, więc obie strony mierzy ten sam detektor. Głowę osoby liczy
  `encode` na wycinku zdjęcia w obrębie maski i zapisuje w planie (`head`, opcjonalne). Głowę postaci
  liczy `composite` na wyciętym renderze. Wykrycia wyższe niż `head_max_height_ratio` (0,7) obrazu
  albo większe niż `head_max_area_ratio` (0,5) to cała postać, nie głowa. Wykrycia zagnieżdżone
  w najlepszym (twarz w turbanie) są łączone, żeby nakrycie głowy się liczyło. Zwykłe nakładanie
  się nie wystarcza, bo w kasynie zlewało głowę blondyna z sąsiednią w prostokąt 823 px.
- **Detektor chodzi na CPU** (`head_device`). Obok transformera Qwen od wypełniania w plastrze 48 GB
  się nie mieści, a `rembg` puszczony przed załadowaniem Qwena rozdmuchuje arenę onnxruntime
  i Qwen już nie wchodzi. Kolejność w `composite_stage`: najpierw Qwen, potem wycinanie i głowy.
- **`HeadFit`**: skala to `head_allowance` (1,1) razy stosunek rozmiarów głów (pierwiastek z pola),
  nigdy więcej niż dopasowanie do wysokości i nigdy mniej niż `min_head_scale_ratio` (0,7) tej skali.
  Postać stoi na dolnej krawędzi prostokąta, a środek jej głowy jest nad środkiem głowy człowieka.
  `visible_height` liczy się teraz względem wysokości narysowanej postaci, nie prostokąta.
- **Tylko popiersia.** Ludzie widoczni w całości mają realistyczne małe głowy, postacie z serialu
  duże, więc na zdjęciu grupowym wszystko skurczyło się do 0,55 i nad postaciami zostały dziury,
  które Qwen wypełnił ciemną mazią (`head_v1`). Dla `shows_whole_figure` zostaje dopasowanie do wysokości.
- **Efekt.** Kasyno: Sułtan 0,83, zza niego widać teraz Bombę z hełmem. Bar: prawy Sułtan jest cały,
  nie przykrywa go wielki Bomba. Grupa bez zmian.
- **Co zostaje.** Bomba za Sułtanem w kasynie ma kanciasty, prosto ucięty tułów; Torpeda w kasynie
  wyjeżdża za lewą krawędź, bo jej głowa idzie za głową człowieka przy krawędzi; w prawym górnym
  rogu kasyna wypełnianie zostawiło łuk; prawy Bomba w barze ma pod spodem szary sweter człowieka.

## Wtapianie i decyzja o stylu, 2026-10-10 w nocy

**Dorian zdecydował: postacie zostają płaskie jak w serialu.** Nie przerabiamy LoRA na 3D ani na światłocień.
Etap `transform scene` zmienił rolę: startuje z gotowego kompozytu, a nie z płyty, i przemalowuje każdą postać
z jej LoRA w obrębie tego, co faktycznie narysowano (`masks/<foto>_person<n>_drawn.png`, zapisywane przez
`composite`), poszerzonego o `scene_mask_dilation_ratio` (0,03). `scene_strength` 0,45: wygładza krawędzie
i usuwa proste cięcia, nie zmienia stylu. 0,6 zaczyna krzywić twarze, 0,75 rozbija postacie częściowo
zasłonięte. Porównanie w `data/output/blend_v1/scenes_*`. `min_visible_fraction` spadło na 0,2, żeby
w kasynie weszła osoba za Sułtanem, ale wychodzi z niej tylko skrawek hełmu zza turbanu.
Następny krok to proporcje: postać dopasowana do wysokości osoby ma głowę dużo większą niż ludzka
(Sułtan), więc zasłania sąsiadów. Trzeba skalować tak, żeby głowa postaci odpowiadała głowie człowieka.

## Stan na 2026-10-10 późnym wieczorem

Druga runda po uwagach Doriana („w barze zamienieni tylko dwaj, a powinni wszyscy przy stole; w kasynie źle
wycięte tło”). Wynik w `data/output/quad_v10`, przebiegi pośrednie `quad_v6` do `quad_v9`, prototyp
wypełniania w `data/output/fill_proto`.

- **Pierwszy plan z głębi.** `transform/depth_estimator.py` (Depth-Anything-V2-Large) daje mapę dysparycji,
  `nearness` liczy medianę dysparycji pod maską osoby względem najbliższej. Osoba wchodzi, jeśli
  `nearness >= foreground_depth_ratio` (0,2) albo spełnia stare kryteria wysokości lub powierzchni
  (`foreground_area_ratio` spadło na 0,12). Bar: 7 z 13, wszyscy przy stole, dalsze stoliki zostają.
  Sama wysokość prostokąta to zły sygnał, bo siedzący przy stole mają niskie prostokąty.
- **Wypełnianie resztek Qwenem zamiast LaMa.** `QwenBackgroundFiller` (inpainting Qwen-Image bez LoRA)
  maluje w oknie wokół resztki z promptem „realistic photograph of the room behind” i negatywem na ludzi
  i rysunki. Przy `fill_strength` 1,0 wymyśla nowe pokoje (drzwi, korytarze), 0,85 dorysowuje kanapy
  i ludzi w niebieskim, 0,55 trzyma się płyty LaMa i tylko ją wyostrza. Postaci nie rusza, bo wynik jest
  maskowany zakryciem. Prompty wypełniania koduje etap `encode`, stare katalogi przebiegów trzeba
  przekodować.
- **Postać poszerzana do 1,3 raza** (`max_horizontal_stretch`), żeby wąskie popiersie zakryło szerszego
  człowieka.
- **Strzępy postaci** odpadają, gdy widać mniej niż `min_visible_fraction` (0,35) albo widoczna część
  sięga mniej niż `min_visible_height` (0,5) wysokości osoby. To drugie usuwa latające głowy.
- **Co zostaje:** cięcia na bokach tam, gdzie postać dotyka krawędzi sylwetki; Bomba po prawej w barze
  ma na brzuchu szarą łatę z renderu; postacie dalej są płaskie, bez dopasowania światła; LoRA niczego
  w tej rundzie nie przetrenowano, problemy były w kompozycji, nie w tożsamości.

## Stan na 2026-10-10 wieczorem

**Kompozyt przebudowany po uwagach Doriana: szara maź wokół postaci, resztki prawdziwych ludzi, dorysowane
meble i słabe postacie na dalszych planach.** Wynik w `data/output/quad_v5`, etapy pośrednie w `quad_v2`
(nowy detektor i prompt), `quad_v3` (kompozyt) i `quad_v4` (winda z kryterium powierzchni).

- **Tylko pierwszy plan.** `in_foreground` w `transform/person_selection.py` zostawia osoby o wysokości
  co najmniej `foreground_height_ratio` (0,5) najwyższej albo powierzchni co najmniej `foreground_area_ratio`
  (0,35) największej. Drugie kryterium jest dla zdjęć z góry: w windzie najbliższa osoba ma niski prostokąt.
  Reszta zostaje prawdziwa i nie jest wymazywana. Bar: 2 zamienione z 13.
- **Urwane maski.** YOLO obcina maskę do prostokąta, a na selfie prostokąt brodacza zaczynał się na brodzie.
  Pełną sylwetkę miało wykrycie z pewnością 0,13. Detektor bierze teraz wszystkie wykrycia od
  `candidate_confidence` (0,1) i `completed` dokleja do maski większe wykrycie, które ją zawiera
  (`mask_containment` 0,9, najwyżej `max_mask_growth` 1,6 razy), bez pikseli innych osób. Do tego `retina_masks`.
- **Kadrowanie w prompcie.** `shows_whole_figure`: „full figure” tylko dla osoby, która nie dotyka dolnej
  krawędzi i ma prostokąt wyższy niż `whole_figure_min_aspect` (1,8) razy szerokość, inaczej „upper body from
  the waist up”. Prawie wszyscy na tych zdjęciach są ucięci w pasie, a „full figure” kazało modelowi dorabiać
  nogi, stołki i stoliki i zmniejszało postać w kadrze. Render dostaje 10% zapasu nad głową
  (`render_headroom_ratio`) i w prompcie „empty space above the head”, bo popiersie dotykało górnej krawędzi
  i hełmy wychodziły ucięte na płasko.
- **`appearance` dla wszystkich czterech postaci.** Bez tego Bomba w popiersiu tracił mundur i wychodził
  z gołym torsem.
- **Kompozyt.** Postać jest skalowana do wysokości osoby (`height_matched`), nie wpisywana w prostokąt, więc
  wąskie prostokąty nie zmniejszają już postaci. Alfa jest przycinana do poszerzonej sylwetki człowieka
  (`silhouette_margin_ratio` 0,08), ale tylko poniżej `free_top_ratio` (0,45) wysokości prostokąta, bo
  głowy, turbany i rogi postaci są większe niż ludzkie, a meble rosną z dołu. Postać, z której spod bliższych
  widać mniej niż `min_visible_fraction` (0,4), jest pomijana, bo zostawiała same kawałki hełmów.
  Na koniec LaMa łata tylko resztkę: maskę ludzi minus to, co zakryły postacie. Resztki są wąskie, więc
  łata jest ostra, a nie szara.
- **ControlNet na pozę odpadł.** `InstantX/Qwen-Image-ControlNet-Union` ze szkieletem z `yolo11x-pose`
  (prototyp w `data/output/pose_proto`): przy skali 0,8-1,0 Torpeda dostaje hełm i powykręcane ciało,
  selfie daje pozę T, przy 0,5 psuje ręce. Na zdjęciach z popiersiami szkielet ma 3-10 punktów i za mało
  mówi. Sam prompt „upper body” wypełnia kadr lepiej. Model ControlNet leży w cache poda, w kodzie go nie ma.
- **Co zostaje.** Pionowe cięcia na bokach postaci tam, gdzie postać jest szersza od człowieka w dolnej
  części kadru. Postacie dalej wyglądają jak naklejki (brak wtopienia światłem), etap `scene` z niskim
  `scene_strength` nadal niesprawdzony.

## Stan na 2026-10-10 rano

**LoRA przełącza się per osoba.** Pojedyncze `transform.rendering.lora_path` zniknęło, zamiast niego
jest tabela `[transform.characters.<slug>]` z `token` i `lora_path`. Katalog w system promptcie describera
zawiera tylko postacie z tej tabeli, `best_choice` bierze pierwszy wybór zgodny płcią, a gdy żaden nie pasuje,
pierwszy wytrenowany (obie obecne postacie są w kodeksie `MALE`, więc inaczej kobiety by wypadały).
Postacie mogą się powtarzać na jednym zdjęciu, `assign_without_repeats` tu nie działa. Malarz ładuje transformer
raz, wszystkie LoRA jako nazwane adaptery (nazwa to token) i przełącza `set_adapters`. Sprawdzone
w `data/output/duo_probe`: na jednym zdjęciu stoją obok siebie Torpeda i Bomba. `transform encode`
przyjmuje `--character SLUG`, żeby wymusić jedną postać, `--token` i `paint --lora` zniknęły.
Claude wybrał Torpedę dla 2 z 34 osób, przy dwóch postaciach to uczciwy ranking, nie błąd.

**Wyciek pamięci w enkoderze promptów.** `encode_prompt` liczył się z gradientem, `embeds.cpu()` trzymał graf
na GPU i każdy prompt zjadał ok. 0,5 GB. Przy 34 promptach się mieściło, przy 68 kończyło się assertem NVML.
`QwenPromptEncoder.encode` ma teraz `torch.inference_mode()`.

**Malowanie w scenę inpaintingiem przegrało.** Etap `transform scene` (`QwenScenePainter`,
`transform/scene_inpainting.py`) maluje postać `QwenImageInpaintPipeline` w płytę, w oknie wokół osoby,
w obrębie jej maski. Przy `scene_strength` 1.0 LoRA uczona na białym tle zalewa bielą każdy kawałek maski,
którego nie zajmie postać, a postać się rozpływa. Wynik w `data/output/duo_probe/scenes`, kompozyt
naklejkowy w tym samym katalogu jest wyraźnie lepszy. Następna próba: ten sam etap, ale startowy obraz
to gotowy kompozyt i `scene_strength` ok. 0,4-0,5, żeby model wtapiał naklejkę, a nie malował od zera.

**Trzecia postać: Faraon, token `brummok`, krok 1400**, `data/loras/brummok_v1`. Zbiór
`single_brummok_clean`, 19 kadrów, tylko szkieletowy robot z nemesem i czerwonymi oczami (wersja z czarną
twarzą i niebieski mech odpadły). 1200 jest kanciasty, 1600 zaczyna mazać tułów, 1400 trzyma nemes w paski.

**Faraon gubił nemes na zdjęciach, dopisek w prompcie to naprawił.** Próbki treningowe są frontalne,
a osoby przypisane Faraonowi stały bokiem, więc w `quad_probe` wychodził szary szkieletowy robot bez
nakrycia głowy. `[transform.characters.<slug>]` przyjmuje teraz opcjonalne `appearance`, które
`TrainedCharacter.subject` wstawia zaraz po tokenie, w obu promptach (render i scena). Dla Faraona to
`gold and blue striped nemes headdress, glowing red eyes`. Pierwsza wersja miała jeszcze słowo `pharaoh`
(`data/output/quad_nemes`) i duża postać na pierwszym planie w barze zeszła w generycznego złotego faraona
z ludzką twarzą. Bez niego (`data/output/quad_nemes2`) wszystkie trzy rendery to szkieletowy robot
z nemesem i czerwonymi oczami. Dopisek ma nazywać cechy, nie archetyp, bo archetyp przykrywa LoRA. W treningu opis wyglądu w podpisie szkodził tokenowi (v4), przy inferencji to inna sprawa:
LoRA już jest, a dopisek tylko ją dociąga.

**Etykiety klastrów kłamały i dwa treningi poszły w kosz.** Karty `admiral-maurycjusz-borubar` przedstawiały
Sułtana Kosmitów w hełmie z rogami, więc `vothrek` (`data/loras/vothrek_v1`) to Sułtan w hełmie, nie admirał,
i nie jest używany. Karty `sultan-kosmitow` przedstawiały nieznaną postać w czarnym turbanie (klastry 179
i 441, teraz `UNKNOWN`), więc `iskaren` w tej wersji nie był trenowany. Dorian potwierdził: Sułtan bez hełmu
to klastry 255 i 270 (biały turban z różowym klejnotem, czerwone rogi, brązowa twarz), Sułtan w hełmie
to 293. Poprawki są w `labels.toml` z adnotacją, kopia przed nimi w `labels_before_sultan_fix.toml`.
Prawdziwy Admirał Borubar nie jest znaleziony, pozostałe klastry z jego etykietą (175, 186, 287, 348, 350,
409) są niesprawdzone. **Zasada: przed każdym treningiem nowej postaci pokaż Dorianowi arkusz kadrów
i czekaj na potwierdzenie, kto to jest.** Etykieter Claude'a myli się na postaciach drugoplanowych.

**Czwarta postać: Sułtan bez hełmu, token `iskaren`, krok 1200**, `data/loras/iskaren_v1`. Kadry wycięte
od nowa z klatek klastrów 255 i 270 (`data/references/sultan_frames`, `wanted.txt`) do
`data/references/cards_sultan_raw/sultan-kosmitow`, arkusz 76 kandydatów w
`data/training/curation/sultan-kosmitow-bez-helmu.jpg`, wybrane 20 w `iskaren-zbior.jpg`, zatwierdzone
przez Doriana. Materiał to same zbliżenia do torsu, z resztkami tła (sztaluga, fotel, żółte pasy).
Sztaluga ani fotel nie przeszły do próbek, ale ciało model wymyśla, a kolor turbanu pływa: na 1200 biały
albo czerwony, od 1400 żółty na każdej próbce, na 1600 strój głowy się rozpada. Zbiór jest w
`/root/training/single_iskaren_clean` na podzie, lista w `single_iskaren_kept.txt` obok.
`/root/prune_runs.sh` po każdym przebiegu kasuje wszystko poza krokami 1200, 1400, 1600, bo dysk ma 130 GB,
a ai-toolkit trzyma własną kopię modelu obok `/root/hf`.

**Pod i środowisko lokalne.** Pod `69.8.146.165:11506`, alias `runpod` w `~/.ssh/config` w WSL, klucz
`~/.ssh/Personal` (nie `id_ed25519` i nie `dorian`). Skrypty z `scripts/` odpalaj z WSL, Git Bash nie ma
rsynca. Lokalny `.venv` jest uszkodzony (`python` ma 0 bajtów), testy idą na podzie.
`bootstrap_pod.sh` nie instalował `peft`, bez którego `load_lora_adapter` się wywraca, już instaluje.

## Stan na 2026-09-10

Druga postać ma LoRA. Torpeda, token `tuvvel`, dwadzieścia ręcznie wybranych kadrów, rank 32,
2000 kroków. Najlepszy jest **krok 1400**, `data/loras/tuvvel_v1/bombifikator_tuvvel_lora_v1_000001400.safetensors`,
ta sama okolica co przy `klombu`. Od 1600 w górę portret zamienia się w sam hełm z nosem.
Próbki ze wszystkich jedenastu zapisów leżą w `data/training/samples_tuvvel_v1`.

**Torpeda to żółty kombinezon i łososiowe włosy, tak zdecydował Dorian.** Wersja w mundurze
Gwiezdnej Floty pod srebrnym hełmem to ten sam typ twarzy, ale nie ten wygląd, więc 23 z 26 klastrów
tej postaci wróciły do `UNKNOWN` w `data/references/labels.toml` z adnotacją o powodzie.
Kopia poprzedniego pliku to `data/references/labels_before_torpeda_fix.toml`, klastry z żółtym strojem
to 419, 457 i 459. Zostało 41 kart, po kuracji 20.

**Kuracja ma teraz narzędzie.** `training sheet --dataset <katalog> --out <plik>` rysuje ponumerowany
arkusz całego zbioru, jeden kafelek na kadr z nazwą pliku pod spodem. Arkusze obsady MAIN leżą
w `data/training/curation/`. Zasady wyboru: jeden wygląd, tło faktycznie wycięte, żadnych napisów
w kadrze, czytelna sylwetka, bez duplikatów, cel dwadzieścia sztuk.

**Trzy postacie MAIN odpadają bez przeetykietowania.** `michal-glus` trzyma cztery różne stwory,
`janusz-sram` to 28 duplikatów tego samego kadru na nieusuniętej kanapie, `sebek-bak` ma 22 prawie
identyczne klatki jednego żołnierza. Do treningu nadają się `admiral-maurycjusz-borubar`,
`faraon-onanhutep` i `sultan-kosmitow`, każdy po kuracji arkusza.

**Trzy rzeczy naprawione po drodze.** `rembg` chodził po procesorze, 21 sekund na kadr, bo onnxruntime
nie widzi cudnn, którego dostarcza torch; `reference_builder/onnx_cudnn.py` ładuje `libcudnn.so.9`
przed sesją i przebudowa kart jednej postaci trwa 30 sekund zamiast 20 minut. `ReferenceStore`
zostawiał stare pliki, gdy nowy zbiór był krótszy, więc katalog postaci mieszał dwa przebiegi.
`references build --slug` liczy jedną postać zamiast całej obsady.

**Co jest na dysku lokalnie, a co tylko na podzie.** Lokalnie leżą checkpointy Torpedy
(`data/loras/tuvvel_v1`), próbki, przebudowane karty `data/references/cards/chorazy-torpeda`,
poprawiony `labels.toml` i wszystkie przebiegi z `data/output`. Na podzie zostaje cache modeli,
kadry `data/references/crops` (5,2 GB) i katalog `/root/training`. Pod dalej stoi i kosztuje,
po ściągnięciu wyników można go zgasić.

**Uruchamianie treningu jest szablonem.** `training/configs/single_character_lora.yaml` ma
`RUN_NAME_PLACEHOLDER`, `TOKEN_PLACEHOLDER` i `DATASET_PLACEHOLDER`, a `scripts/start_training.sh`
podstawia je z `RUN_NAME`, `TOKEN` i `DATASET`. Torpeda poszła tak:
`RUN_NAME=bombifikator_tuvvel_lora_v1 CONFIG=training/configs/single_character_lora.yaml TOKEN=tuvvel DATASET=/root/training/single_torpeda scripts/start_training.sh`.
Z cache poda zniknęły modele Edit-2509 i Nunchaku, bo po zmianie na LaMa nikt ich nie używa.

## Stan na 2026-09-09

Płytę tła robi LaMa, nie Qwen. `transform/lama_inpainter.py` ładuje torchscriptowego `big-lama.pt`
(196 MB, pobierany raz do `data/weights`) i wypełnia całą maskę ludzi jednym przejściem,
a `render_plate` tylko pilnuje budżetu rozdzielczości (`plate_pixels`, domyślnie 2048)
i skaluje wynik z powrotem. Siedem zdjęć z `data/input` idzie w 40 sekund zamiast 113 minut,
bo nie ma już okien kontekstu, trzech próbek na osobę ani czterdziestu kroków dyfuzji.
Wynik jest w `data/output/klombu_lama`, poprzednie przebiegi zostają do porównania
w `klombu_plate` (Qwen, kontekst 1.0) i `klombu_wide` (Qwen, kontekst 2.0).

**Sylwetki znikły.** Qwen zostawiał w miejscu człowieka płaską plamę w kolorze skóry, bo nie dostawał
maski i nie wiedział, gdzie ma wypełniać. LaMa dostaje maskę, więc w barze wstawia ścianę i lokal
w głębi, a w aucie podsufitkę i wnętrze. Duże dziury wychodzą rozmyte, to normalne dla LaMa
i kompozyt tego nie widzi, bo w te miejsca wchodzi postać.

**Strojenie okna kontekstu było ślepą uliczką.** `plate_context_ratio` 2.0 dołożył trochę struktury
przy krawędziach, ale sylwetki zostały, a na jednym kadrze doszły nowe pomarańczowe smugi.
Nie wracaj do sterowania promptem tam, gdzie problem rozwiązuje maska.

**Rekwizyty zostają nierozwiązane i to jest trzecie podejście.** Ani prompt, ani wycinanie nie działa:
- Mocniejszy negatyw z wyliczonymi meblami (`table, desk, tablecloth, chair, stool, bench, sofa, counter`)
  nie usuwa stolika, tylko przemalowuje go na inny kolor, a na jednym kadrze dokłada ramę obrazu.
  Sam pozytyw też nie pomaga: fraza `the whole character alone in an empty frame` dorysowała
  dosłownie ramy obrazów. Przebiegi leżą w `data/output/klombu_props` i `data/output/klombu_neg`.
- Zmiana modelu w `rembg` nic nie daje. `u2net`, `isnet-anime` i `isnet-general-use` trzymają stolik
  jako pierwszy plan, bo dla nich to po prostu obiekt na białym tle.
- SAM (`facebook/sam-vit-base`) z punktami wyprowadzonymi z alfy albo nie wykrywa mebla,
  albo zjada postać. Na 34 renderach heurystyka rozszerzenia dolnych wierszy zgłosiła 8 kadrów,
  z czego 5 trzeba było cofnąć, a przy jednym z pozostałych zostały strzępy tułowia.
Wniosek: prompt i segmentacja są wyczerpane, mebel bierze się z pozy siedzącej w priorze modelu.
Następna próba powinna atakować generację, nie postprodukcję.

**Nunchaku wyleciało z projektu.** Edytor FP4 istniał wyłącznie po to, żeby robić płytę,
więc razem z `QwenEditor` zniknął wheel w `scripts/bootstrap_pod.sh`, prefetch transformera
Edit-2509 i pozycja w `requirements.txt`. `transform/qwen_editor.py` nazywa się teraz
`transform/qwen_painter.py`, bo zostały w nim same malarze i enkoder promptów.
Pin `diffusers==0.36.0` zostaje, bo pipeline'y Qwen-Image dalej na nim stoją.

## Stan na 2026-09-08

LoRA `klombu` przeszła end to end na siedmiu zdjęciach z `data/input`, 34 osoby, wszystkie zamienione
na Kapitana Bombę z wymuszeniem postaci. Wyniki w `data/output/klombu_probe`: złożone kadry,
`renders/` z pojedynczymi postaciami na białym tle i `plates/` ze zdjęciami po usunięciu ludzi.
Malowanie 32 nowych renderów zajęło 16 minut, ok. 30 s na postać przy 40 krokach.

**Tożsamość trzyma i to jest rozstrzygnięte.** Srebrny hełm z wizjerem, brązowa broda, biały mundur
z czerwonymi naramiennikami i czarne buty są na każdym renderze, także w kadrach wielkości stu pikseli
w tle. Krok 1400 wybrany przy ocenie próbek broni się na prawdziwych zdjęciach. LoRA na postać
jest właściwą drogą, nie trzeba do tego wracać.

**Poza działa lepiej, niż mówił poprzedni stan.** Na zdjęciu z auta postać z telefonem w wyciągniętej
ręce robi selfie, bo tak opisał ją Claude. Tekstowy opis pozy to sygnał słaby, ale nie zerowy,
więc ControlNet na pozę przestaje być warunkiem koniecznym i staje się ulepszeniem.

**Wąskim gardłem jest teraz kompozycja, nie tożsamość.** Trzy rzeczy psują wynik:
- Przy pozach siedzących model dorysowuje meble, mimo `props, furniture` w negatywnym promptcie,
  a `largest_component_only` bierze stolik czy krzesło razem z postacią, bo alfa jest spójna.
- Płyta tła halucynuje. Na parkingu wstawiła dwa czerwone lejki w miejsce człowieka, w barze
  zostawiła brązowe rozmyte plamy.
- Postacie wyglądają jak naklejki. Brak cienia i brak dopasowania tonu do sceny.

**Inferencja na tym podzie wymaga dwóch procesów.** Text encoder Qwen2.5-VL zajmuje 16,9 GB,
transformer bf16 40,9 GB, a plaster MIG 2g.48gb daje 50,8 GB. `enable_model_cpu_offload` nie zdejmuje
encodera, zanim accelerate wciąga transformer, a zwolnienie w tym samym procesie też nie działa:
po `text_encoder = None` i `empty_cache` wolna pamięć spadła z 33,5 do 13,1 GB zamiast wrócić do 50.
Dlatego etap enkodowania promptów kończy się razem ze swoim procesem i zapisuje embeddingi na dysk,
a etap malowania startuje na czystym GPU.

**Assert NVML czytaj jako brak pamięci.** `RuntimeError: NVML_SUCCESS == r INTERNAL ASSERT FAILED`
w `CUDACachingAllocator.cpp` to zamaskowany OOM: PyTorch buduje komunikat o braku pamięci przez NVML,
a NVML w plastrze MIG odmawia. Nie szukaj w tym błędu sterownika.

**Skrypt sondy jest poza repo**, leży na podzie jako `/root/bombifikator/klombu_probe.py`
i ginie przy następnym `scripts/sync_pod.sh`. Wymusza jedną postać na wszystkich osobach,
ma etapy `encode` i `paint`, wczytuje z dysku gotowe płyty i gotowe rendery, więc restart
po awarii nie powtarza pracy. `transform photo` dalej nie umie przełączać LoRA per osoba,
`transform.rendering.lora_path` to jedno pole na cały przebieg.

**Naprawione przy okazji:** `scripts/bootstrap_pod.sh` nie stawiał działającego środowiska na tym
obrazie. Brał torcha 2.4.1+cu124 przez `--system-site-packages`, celował `HF_HOME` w nieistniejący
`/workspace` i miał wheel Nunchaku przypięty na cp312 przy pythonie 3.11. Teraz instaluje własnego
torcha 2.8.0+cu128 i składa nazwę wheela z wersji interpretera. Lokalna kopia checkpointu 1000
była ucięta, 490 MB zamiast 590 MB, i została dociągnięta.

## Stan na 2026-09-07

Tożsamość wchodzi w wagi. Rozstrzygnęła to LoRA jednej postaci: Kapitan Bomba, token `klombu`,
dwadzieścia ręcznie wybranych kadrów, rank 32, 2000 kroków, zapis co 200.
Najlepszy jest **krok 1400**, `data/loras/klombu_v1/bombifikator_klombu_lora_v1_000001400.safetensors`.
Trzyma srebrny hełm, brązową brodę, biały mundur z czerwoną odznaką i czarne buty na wszystkich
czterech promptach naraz, także na pustyni i na czerwonej kanapie. Od 1600 w górę idzie
przetrenowanie: broda znika, twarz robi się jednolicie pomarańczowa, hełm zielenieje.
Próbki ze wszystkich jedenastu zapisów leżą w `data/training/samples_klombu_v1`.

**Co to znaczy.** Wąskim gardłem jest jakość kart referencyjnych, nie tokenizacja, nie format podpisu
i nie liczba kroków. Dwadzieścia dobranych ręcznie kadrów dało to, czego 1414 zebranych automatycznie
nie dało przez cztery przebiegi. Ręczny przegląd wszystkich 60 kart `tytus-bomba` zostawił 20 sztuk.
Odpadło 40: nieusunięte tło (kanapa, pustynia, ciemne i niebieskie sceny, wyblakłe kadry z napisami),
blondyn bez hełmu jako osobny wygląd tej samej postaci oraz obca postać w czarnym hełmie z napisem PKS.
Zapis, które kadry zostały, jest w `data/training/single_klombu_clean/kept_from_cards.txt`.

**Trening jednej postaci.** `training single-dataset --slug <slug> --out <katalog>` buduje zbiór
dla jednej postaci, tokeny liczy po pełnej obsadzie, więc slug dostaje ten sam token co zawsze,
a mapa tokenów ląduje w katalogu zbioru, żeby nie nadpisać wspólnego `data/training/tokens.toml`.
Konfiguracja przebiegu to `training/configs/single_character_lora.yaml`.
`scripts/start_training.sh` bierze teraz nazwę pliku konfiguracji z `CONFIG`, więc
`RUN_NAME=... CONFIG=training/configs/single_character_lora.yaml scripts/start_training.sh`.

**Dlaczego v5 nie wystarczył.** Gołe podpisy `{token}, {styl}` niczego nie naprawiły. Cztery prompty
próbek na wspólnym ziarnie dają na kroku 6000 jeden archetyp, a rozjazd pikseli spada z 58 na kroku 0
do 14 na 6000, przy minimum 3,9 między dwoma tokenami. Trening zbliżał tokeny do siebie zamiast je
rozdzielać. Checkpointy leżą w `data/loras/v5`, próbki w `data/training/samples_v5`.

**Kolejne kroki.** Przenieść kurację na resztę obsady: `background_remover` przepuszcza kadr,
w którym `rembg` wyciął postać razem z tłem, a klastry mieszają różne wyglądy tej samej postaci
pod jednym slugiem. Dopiero czyste karty mają sens jako wejście do LoRA na całą obsadę.

## Stan na 2026-09-06

Trwa trening v5, pierwszy z gołymi podpisami, puszczony od nowa. Pierwsze podejście z 5 września
przepadło razem z podem: po restarcie `/root` przyszedł pusty, bez ai-toolkit, bez cache modeli,
bez zbioru i bez ani jednego checkpointu. Ściągaj checkpointy w trakcie przebiegu, nie na końcu.

Pod: `69.8.146.165`, port `11188`, alias `runpod` w `~/.ssh/config` (klucz `~/.ssh/dorian`,
nie `id_ed25519`). Karta to RTX PRO 6000 Blackwell w plastrze MIG 48 GB, dysk kontenera 130 GB.
Host i port zmieniają się po każdym restarcie poda.

**Co robić po powrocie.** Sprawdź, na którym kroku jest trening:
`ssh runpod 'tail -c 250 /root/logs/bombifikator_identity_lora_v5.log | tr "\r" "\n" | tail -1; df -h /root | tail -1'`.
Tempo to ok. 3,3 s na krok, czyli 6000 kroków plus dwanaście serii próbek wychodzi na jakieś sześć godzin.
Przebieg wystartował 6 września ok. 12:20.
Checkpointy leżą w `/root/training/output/bombifikator_identity_lora_v5/`, dwanaście zapisów co 500 kroków,
i trzeba je ściągnąć razem z `samples/` (`RUN_NAME=bombifikator_identity_lora_v5 scripts/pull_training.sh`),
zanim pod zniknie.

**Dlaczego v4 nie wystarczył.** Rozdzielne tokeny naprawiły tokenizację, ale nie tożsamość.
Ocena kroku 4500 na wszystkich 32 tokenach jest w `data/training/previews_v4_4500/`, a rozstrzygająca
kontrola w `data/training/control_v4_4500/`. Każdy plik kontrolny to trzy rzędy: podpis pełny,
sam opis wyglądu i sam token. Między postaciami różnica pikseli wynosi 30-43 na 255 dla podpisu pełnego,
32-43 dla samego opisu i tylko 6-8 dla samego tokenu. Czyli całą tożsamość niósł tekstowy opis wyglądu
doklejony do podpisu, a token dalej nie znaczył nic. To był dokładnie ten opis, który v4 dodał,
żeby pomóc.

**Co zmienia v5.** Podpis to `{token}, {styl}` i nic więcej, `build_caption` nie przyjmuje już postaci.
Skoro opis wyglądu odbierał tokenowi pracę, token dostaje ją z powrotem, bo nie ma alternatywy.
Zbiór przebudowany, `data/training/identity` to te same 1414 obrazów z nowymi podpisami,
poprzednie leżą w `data/training/identity_v4_old`. `walk_seed` zbite na `false`, żeby cztery prompty
próbek dzieliły ziarno i dało się je porównywać między tokenami, bo chodzące ziarno myliło mnie
przy v3 i v3b.

**Stawianie poda od zera, kolejność, która działa.** `scripts/bootstrap_pod.sh` stawia środowisko
do inferencji, nie do treningu, i nie tknie ai-toolkit. Trening wymaga ręcznie:
`apt-get install -y rsync` (obrazy RunPoda go nie mają, a wszystkie skrypty na nim stoją),
`git clone --depth 1 https://github.com/ostris/ai-toolkit.git /root/ai-toolkit`,
własny venv z `torch==2.8.0 torchvision torchaudio==2.8.0` z indeksu `cu128` (bez przypiętego
torchaudio dociąga się 2.11 i nie ładuje rozszerzenia), potem `pip install -r requirements.txt`.
Python na obrazie to 3.11, więc wheel Nunchaku cp312 tu nie wejdzie, ale do treningu nie jest potrzebny.
Zbiór idzie na górę przez `tar czf - -C data/training identity | ssh runpod 'tar xzf - -C /root/training'`,
zanim rsync w ogóle istnieje na podzie, albo rsyncem po jego instalacji, ale wtedy katalogi docelowe
trzeba założyć wcześniej (`mkdir -p /root/training/identity /root/training/configs /root/logs`),
bo rsync nie tworzy brakujących rodziców. Qwen-Image ai-toolkit ściąga sam przy pierwszym
uruchomieniu, ok. 46 GB i kilkanaście minut. `HF_HOME=/root/hf` ze `scripts/start_training.sh`
jest martwe, wagi lądują w `/root/ai-toolkit`. Ten sam dysk, więc nie boli.

**Dlaczego v2, v3 i v3b były do wyrzucenia.** Nie z powodu liczby kroków, tylko dlatego, że tożsamość
nigdy się nie nauczyła. Ocena v3b krok 4500 na wszystkich 32 tokenach (`training preview --lora`)
pokazała, że prawie wszystkie tokeny zwijają się do trzech archetypów, a `bmb31` przy 60 referencjach
daje na czterech ziarnach cztery różne postacie. Kontrola rozstrzygnęła sprawę: `bmb31` i `bmb08`
w formacie podpisu treningowego, przy tych samych ziarnach, dają praktycznie ten sam obraz
(średnia różnica pikseli 9 na 255). Token nie wpływał na wynik w ogóle, decydowało ziarno.
LoRA nauczyła się stylu serialu i uśrednienia zbioru.

Winne były dwie rzeczy naraz. Tokeny `bmb01` do `bmb32` dzieliły prefiks i różniły się dwiema cyframi,
więc po tokenizacji text encoder widział dla wszystkich 32 postaci niemal identyczne warunkowanie.
Podpisy poza tokenem były dosłownie takie same (`{token}, a {species}, {styl}`), a kodeks miał
opisy wyglądu, których nikt nie używał.

**Co zmienia v4.** Tokeny to rozdzielne pseudosłowa z `training/configs/identity_tokens.toml`
(`klombu` to Kapitan Bomba, `tuvvel` to Torpeda), przypisywane po kolejności slugów.
`training/token_vocabulary.py` odrzuca duplikaty i tokeny dzielące trzyznakowy prefiks, więc błąd v3
nie wróci po cichu. Podpisy niosły karnację, strój i trzy pierwsze cechy szczególne z kodeksu,
składane przez `codex/character_appearance.py`. To właśnie ten opis okazał się szkodliwy i v5 go
z podpisu wyrzucił, ale `character_appearance` dalej obsługuje podgląd (`training/token_preview.py`)
i inferencję (`transform/character_prompt.py`).
Zbiór to 1414 obrazów, 32 postacie, `max_step_saves_to_keep: 12` zamiast 3, bo dysk wreszcie pozwala
i wybór checkpointu przestaje być loterią.

**Cztery pułapki przy uruchamianiu, wszystkie już trafione.**
Pierwsza: `nohup python ... &` wewnątrz `ssh POD 'bash -c ...'` nie przeżywa zamknięcia sesji,
bo backgroundowany jest cały łańcuch, nie sam python. Dlatego `setsid nohup ... < /dev/null &`.
Druga: dysk kontenera. Jeden checkpoint to 2,36 GB, `optimizer.pt` 2,39 GB, dwanaście zapisów
to ok. 31 GB. Obecny pod ma 130 GB, poprzedni miał 30 GB i dwa przebiegi na tym padły.
Trzecia: wolumen sieciowy nie jest gwarantowany. Po jednym restarcie `/workspace` przyszedł jako pusty
dysk 20 GB, bez ai-toolkit, bez cache modeli i bez zbioru. Dlatego wszystko idzie teraz na `/root`,
a `scripts/start_training.sh` używa `/root/training/configs`, `/root/logs` i `HF_HOME=/root/hf`.
Czwarta: obraz poda potrafi mieć torcha, który nie ma kerneli na Blackwella. Ten przyszedł
z 2.4.1+cu124, `torch.cuda.is_available()` zwracało `True`, a każdy `matmul` na GPU się wywalał.
Trzeba postawić własny venv z torchem 2.8.0+cu128, do tego `torchaudio==2.8.0` przypięty z tego samego
indeksu, bo bez wersji dociąga się 2.11 i nie ładuje rozszerzenia. `rsync` na tym obrazie też nie ma.

**Mapa tokenów.** Obowiązuje `data/training/tokens.toml` z przebiegu, który faktycznie trenował.
Przy v4 generuje ją `training dataset` razem ze zbiorem, więc jest spójna z podpisami.

**Ocena LoRA wymaga poda z dyskiem kontenera co najmniej 120 GB**, bo transformer bf16 waży 40,9 GB.
`training preview --lora <plik>` renderuje po cztery próbki na każdy z 32 tokenów, ok. 5 minut
na postać, czyli niecałe 3 godziny na komplet. To jedyna ocena, która odpowiada na pytanie o tożsamość;
cztery prompty próbek z chodzącym ziarnem wprowadziły mnie w błąd przy v3 i v3b.

**Wyniki przebudowy etapu 2:** 28676 kadrów z 16071 klatek, 509 klastrów, 13200 kadrów w klastrach,
223 klastry nazwane, 35 postaci, 1499 referencji, z tego 32 postacie z pokryciem `FULL`.
Kapitan Bomba ma 60 referencji zamiast 16 i jego zestaw jest jednolity tożsamościowo.

**Cztery błędy naprawione po drodze**, wszystkie zacommitowane:
- `medoid_row` materializował tablicę N×N×768, czyli 5,8 GB dla jednej postaci. Teraz przez macierz
  Grama, 0,2 s zamiast minut.
- `rembg[gpu]` ciągnie `onnxruntime-gpu` zbudowany pod CUDA 13, a pod ma 12.8, więc leciało po CPU,
  21 s na kadr zamiast 0,27 s. Wersja przypięta na `onnxruntime-gpu==1.22.0`.
- `coverage_of` porównywał liczbę referencji z `target_references`, więc podniesienie targetu na 64
  zepchnęło prawie wszystkie postacie na `THIN` i `training dataset` brał tylko dwie. Próg pełnego
  pokrycia jest teraz osobny (`full_reference_threshold`, 16).
- `QwenCharacterPainter` ładował transformer bazowy z Nunchaku, który LoRA nie przyjmie. Teraz bierze
  bf16 wprost z `Qwen/Qwen-Image` z `enable_model_cpu_offload`.

**Co zostaje nierozwiązane:** na ok. jednej czwartej kart tło nie jest usunięte (kanapa, pustynia,
ciemne sceny). `background_removed` łapie tylko całkowitą porażkę `rembg`, a tu model wycina blob
razem z tłem, więc alfa nie jest w pełni nieprzezroczysta. Do poprawy przed ewentualnym v5.

## Stan na 2026-08-31

Etap 4, LoRA tożsamości v2 wytrenowana do końca: rank 128, alpha 128, 6000 kroków, ok. 7 godzin
na RTX PRO 6000. Plik lokalnie w `data/loras/identity_v2.safetensors`. Nie jest jeszcze oceniona
end to end, bo po drodze wyszły dwa problemy.

Problem pierwszy, blokujący inferencję. Nunchaku nie umie wczytać LoRA do Qwen-Image. Konwertery
LoRA w Nunchaku istnieją wyłącznie dla FLUX, także na gałęzi głównej. PEFT nie wstrzyknie adaptera
w skwantyzowane warstwy (`ValueError: Target module AWQW4A16Linear ... is not supported`).
Do tego klucze z `ai-toolkit` mają prefiks `diffusion_model`, nie `transformer`, więc
`load_lora_adapter` bez `prefix=` cicho nic nie robi i renderuje czysty model bazowy.
Wniosek: malowanie postaci z LoRA wymaga transformera bf16 (40,9 GB z `Qwen/Qwen-Image`),
a ten nie mieści się na podzie z dyskiem kontenera 30 GB i wolumenem 50 GB.
Plik `qwen_image_fp8mixed.safetensors`, na którym uczył `ai-toolkit`, nie jest zamiennikiem:
diffusers odrzuca przy wczytywaniu tensory `weight_scale` i render wychodzi czystym szumem.
Kolejny pod pod inferencję z LoRA musi mieć dysk kontenera co najmniej 120 GB.

Problem drugi, ważniejszy: za mało referencji na postać. `target_references` było 16, a Kapitan Bomba
ma 385 dostępnych kadrów, czyli 369 szło do kosza. Przy 16 referencjach rozłożonych na dwa różne
looki tej samej postaci (hełm w stylu Robocopa i mundur kontra podkoszulek w domu) na każdy wygląd
zostaje po osiem kadrów, za mało, żeby token złapał którykolwiek. Stąd rozpad `bmb30` po kroku 3500
w bezkształtną plamę, podczas gdy tokeny postaci o jednolitym wyglądzie (`bmb16`, `bmb21`, `bmb26`)
poprawiały się do końca. `target_references` podniesione do 64, co daje dataset 1597 obrazów zamiast
525 i 18 z 33 postaci na pełnym targecie.

Uwaga na slugi, żeby nie powtórzyć mojej pomyłki: `tytus-bomba` to Kapitan Bomba. Slug bierze się
z tytułu strony wiki, a `canonical_name` to "Kapitan Tytus Bomba". Etykieter przypisywał ten slug
poprawnie, jego 23 klastry to jedna postać w różnych strojach, nie kilka postaci.
Podobnie `kurvinox` z 82 klastrami: `species = "kurvinox"` i alias "kurvinoxy" znaczą, że to cała rasa,
a nie pojedynczy osobnik, więc token dla niej z definicji uśrednia różnych przedstawicieli.
To samo dotyczy `naukowcy` i `c-qrwozaurscy-kardynalowie`.

Poprawki dodatkowe: `rows_near_medoid` odsiewa kadry odstające od mediany odległości do medoidu
(mediana plus tolerancja razy MAD) zanim zadziała dobór różnorodności, a `background_removed`
odrzuca kadry, na których `rembg` zawiódł i zostało nieprzezroczyste tło (widziałem kanapę, pustynię).
Kolejność ma znaczenie: `select_diverse_rows` celowo bierze kadry najbardziej odległe,
więc bez filtra czystości preferował kadry najmniej reprezentatywne.

Etapy 0, 1, 2 i 3 zrobione i uruchomione. Punkt decyzyjny etapu 3 przeszedł na 7 zdjęciach:
wyniki poniżej progu, więc etap 4 (LoRA) jest otwarty.

Etap 3, architektura po ośmiu wariantach. Obowiązuje wariant per-osoba:
1. YOLO11-seg wykrywa osoby.
2. Claude opisuje każdą osobę i od razu wybiera trzy pasujące postacie z katalogu w system promptcie.
3. Qwen robi płytę tła: to samo zdjęcie z usuniętymi ludźmi. Bierzemy z niej piksele tylko tam,
   gdzie stali ludzie, po dopasowaniu tonu do fotografii i z wtopioną krawędzią. Reszta kadru
   zostaje oryginalną fotografią co do piksela.
4. Qwen rysuje każdą postać osobno na białym tle, `rembg` ją wycina, zostaje największa spójna
   składowa alfa (odcina dorysowane rekwizyty), wklejamy w bounding box osoby od najdalszej.
Kompozycja jest z definicji zachowana, bo poza maskami osób zdjęcie nie jest dotykane.

Warianty odrzucone, nie wracaj do nich:
1. Edycja całego zdjęcia per osoba i wklejanie po masce YOLO. Duchy: Qwen resyntezuje kadr,
   więc postać ląduje gdzie indziej niż sylwetka z maski.
2. Sekwencyjne edycje całego zdjęcia, osoba po osobie. Dryf: z pięciu osób na grupowym zdjęciu
   został jeden stwór na korytarzu.
3. Jedno wywołanie na zdjęcie z wymienionymi wszystkimi osobami. Kompozycja trzyma, ale model
   restyluje ludzi zamiast ich podmienić, dorysowuje osoby i prostuje kadrowanie.
4. Wycinek osoby jako drugi obraz, jako referencja pozy. Model dorysował butelkę i walizkę,
   pozy nie skopiował.
5. Wypełniona czarna sylwetka jako drugi obraz. Poza lepsza, ale tożsamość znika,
   zostaje generyczny brodacz w kolorze postaci.
6. Sam kontur sylwetki. Ciemna bezkształtna plama bez głowy.
7. Dwie karty referencyjne tej samej postaci. Postać bez twarzy z dwiema puszkami piwa.
Wniosek: 2509 traktuje każdy kolejny obraz jako podmiot do zmieszania, nigdy jako strukturę.
Sterowanie pozą przez drugi obraz albo przez prompt nie działa.

Co zostaje nierozwiązane: poza postaci nie odpowiada pozie człowieka, bo opis tekstowy to za słaby
sygnał, a każda próba podania struktury drugim obrazem psuje tożsamość. To wymaga postaci w wagach,
czyli LoRA tożsamości plus ControlNet na pozę.

Czas: ok. 2,5 minuty na zdjęcie z jedną osobą, minuta na każdą kolejną.

Etap 3, stan:
- `transform/` - `transform_config`, `person_models`, `person_detector` (YOLO11-seg), `description_schema`,
  `person_describer`, `matching_encoder`, `person_locator`, `character_prompt`, `character_renderer`,
  `render_size`, `person_eraser`, `person_compositor`, `reference_picker`, `transform_pipeline`.
  Matcher siedzi w `codex/character_matcher.py`.
- `cli/main.py` - doszło `transform photo IMG --out OUT --seed N`.
- Inferencja: Qwen-Image-Edit-2509 w Nunchaku FP4 (`svdq-fp4_r128`), 40 kroków na RTX PRO 6000.
- Testy: 120, wszystkie przechodzą.

Etap 2, wyniki przebiegu (RunPod, RTX PRO 6000 Blackwell 96 GB):
- `data/references/crops/` - 28673 kadry z 16071 klatek, 1026 klatek bez żadnej detekcji, 4,4 GB.
  Detekcja 0,081 s na klatkę, cały przebieg 25 minut.
- `data/references/embeddings.npz` - 28673 x 768, DINOv2-base, 82 MB.
- 511 klastrów HDBSCAN, 13234 kadry w klastrach, 15439 jako szum.
- `data/references/labels.toml` - 293 klastry rozpoznane, 218 `UNKNOWN`, zero błędów API.
- `data/references/cards/` - 33 postacie, 525 referencji z wyciętym tłem, 32 `FULL` i jedna `THIN`
  (`chujew`, 13 kadrów). 289 etykiet odrzuconych jako `UNKNOWN` albo poniżej progu pewności 0,6.
- `reference_builder/` - `reference_config`, `reference_models`, `crop_geometry`, `crop_store`,
  `character_detector`, `crop_harvester`, `torch_device`, `embedding_extractor`, `embedding_store`,
  `character_clusterer`, `cluster_store`, `cluster_builder`, `contact_sheet`, `cluster_labeler`,
  `labeling_schema`, `label_store`, `reference_selector`, `background_remover`, `reference_store`,
  `coverage_marker`, `reference_pipeline`.
- `cli/main.py` - doszły `references detect|embed|cluster|label|build`.
- Testy: 83, wszystkie przechodzą.

Etap 1, wyniki przebiegu:
- `data/episodes/` - 137 ze 142 pozycji, 4.0 GB. Brakujące 5 ma blokadę wiekową na YouTube
  i wymaga ciasteczek zalogowanego konta. Nie ma jeszcze opcji `cookies_from_browser` w konfiguracji.
- `data/frames/` - 16071 klatek z 10129 ujęć, 7.4 GB, manifest TOML w każdym katalogu odcinka.
  Odrzucone: 1300 `TOO_DARK`, 150 `TOO_FLAT`, 115 `TOO_BLURRY`.
- Rozdzielczości mieszane: 640x360, 1280x720 i 1920x1080. Dwa filmy pełnometrażowe w 1080p
  dają razem 2535 klatek, to najlepszy materiał referencyjny.
- `harvester/` - `harvester_config`, `episode_models`, `episode_catalogue`, `episode_downloader`,
  `scene_splitter`, `letterbox_cropper`, `frame_filter`, `frame_manifest`, `frame_harvester`.
- `cli/main.py` - doszły `harvester download` i `harvester frames`.
- Testy: 35, wszystkie przechodzą.

Etap 0, wyniki przebiegu: 499 stron wiki, 175 postaci w `data/codex/characters/` (8 MAIN, 32 RECURRING,
135 EPISODIC), 324 strony odrzucone jako nie-postacie. Ręczny przegląd wciąż nierobiony. Znane wady:
model miesza polskie znaki z ich brakiem, trafiają się literówki, `prominence` jest niestabilne
między przebiegami.

Zrobione wcześniej:
- `sharedkernel/` - `config_provider` (env → TOML → default, `ValueError` z nazwą zmiennej i klucza), `logger`,
  `clients/anthropic_client.py` (structured outputs przez `output_config.format`), `utils/paths.py` (slugify z polskimi znakami).
- `codex/` - `wiki_client` (MediaWiki API, rate limit 1 req/s), `wiki_scraper`, `raw_page_store`,
  `character_models` (frozen dataclasses + enumy), `extraction_schema`, `character_extractor`,
  `character_store` (TOML per postać), `processed_ledger` (wznawianie), `codex_builder` (ThreadPoolExecutor).
- `cli/main.py` - `codex scrape`, `codex extract`, `codex list`.
- Sekrety: `config/.env`, ładowany przez `sharedkernel/env_file.py` (nie nadpisuje zmiennych z shella).
  W ENV wyłącznie sekrety, cała reszta konfiguracji w `config/config.toml`.

Testy: `.venv/bin/python -m unittest discover -s tests -t .`

Git: repozytorium zainicjowane, ZERO commitów. Nic nie commitowałem, bo użytkownik nie prosił.

## Decyzje techniczne i dlaczego

- Discovery przez `list=allpages`, nie przez chodzenie po kategoriach. Wiki jest niekonsekwentna:
  strona `Kurvinox` nie ma żadnej sensownej kategorii, więc crawl kategorii gubił kluczowe strony.
  Kategorie pobierane są mimo to razem z wikitekstem, jako sygnał pomocniczy przy ekstrakcji.
  `codex/category_crawler.py` istniał i został usunięty, nie przywracaj go.
- `species` to zwykły string, nie enum. Zbiór ras w uniwersum jest otwarty.
- Model ekstrakcji: `claude-opus-5`, effort `low`. Zadanie jest mechaniczne, `low` wystarcza.
- Wybrany model edycji obrazu na etap 3: Qwen-Image-Edit 2509 (natywne wejście wieloobrazowe
  osoba+osoba i wbudowany ControlNet). FLUX.1 Kontext odrzucony, bo lepiej trzyma tożsamość twarzy,
  a my tę tożsamość chcemy zniszczyć.
- Prompt cache na system promptcie ekstraktora jest już ustawiony (`cache_control` na bloku system).
- Slug postaci bierze się z tytułu strony wiki, nie z `canonical_name`. Trzy pary różnych postaci
  dzielą imię (Bogdan, Domino, Mateo) i nadpisywały się nawzajem.
- `harvester.player_clients` to łańcuch fallbacku dla yt-dlp. Żaden pojedynczy klient nie działa
  na wszystkim: domyślny gubi część odcinków na 403, `android` ogranicza filmy do 360p.
- `format_selector` preferuje `avc1`. OpenCV nie dekoduje AV1, a YouTube podaje go jako domyślny
  dla materiałów HD - oba filmy dały zero klatek, zanim to wymusiłem.
- `ffmpeg` nie jest potrzebny. Bierzemy pojedynczy strumień wideo bez audio, nic się nie muksuje.
- Klatki próbkowane co ~3 s wewnątrz ujęcia, nie jedna na ujęcie. Jedna na ujęcie dawała ~1400 klatek
  na całą serię, za mało na klastrowanie 175 postaci.
- `letterbox_cropper` obcina czarne pasy przed oceną jakości. Bez tego dobre klatki wypadały jako `TOO_DARK`.
- GroundingDINO zwraca tę samą postać po kilka razy pod różnymi frazami promptu, dlatego
  `crop_geometry.suppress_overlapping` robi class-agnostic NMS po IoU. Bez tego jeden bohater
  dawał trzy niemal identyczne kadry i zaburzał klastry.
- Praca na RunPodzie idzie na dysku kontenera (`/root/bombifikator`), nie na `/workspace`.
  Wolumen sieciowy ma limit ~50 GB i instalacja torcha wywalała się na `Disk quota exceeded`.
- Etykietowanie klastrów odpalamy lokalnie, nie na podzie, żeby nie wysyłać `config/.env` na maszynę.
  Na poda idą tylko `labels.toml`, na dół wracają `cards/` i zaktualizowane karty postaci.
- Katalog postaci siedzi w system promptcie etykietera, więc prompt cache łapie go raz na cały przebieg.
- `scripts/bootstrap_pod.sh` odtwarza całe środowisko na świeżym podzie, `scripts/sync_pod.sh` wysyła kod,
  sekrety, zdjęcia i karty. Pod znika razem z danymi, więc wagi ściągamy przy każdym nowym podzie.
- Matcher na `sentence-transformers` był zepsuty: cosine wszystkich opisów siedział w paśmie 0,44-0,63,
  więc ranking był płaski i `dominik-jachas` trafiał na cztery zdjęcia z siedmiu. Wybór postaci robi teraz
  Claude w tym samym wywołaniu, w którym opisuje osobę, i zwraca ranking trzech. Zależność wyleciała.
- Structured outputs nie przyjmują `minItems` innego niż 0 albo 1. Liczbę elementów tablicy opisuje się
  słownie w `description`.
- Nie zamalowuj dwa razy. Płyta tła wypełnia całą maskę osoby, więc dokładanie `cv2.inpaint` na resztki
  rozmazywało to, co model poprawnie odtworzył, i zostawiało szarą aureolę wokół postaci.
- Płytę trzeba wtopić i stonować. Twarda krawędź maski zostawiała widoczny obrys człowieka nawet przy
  dobrze odtworzonym tle.
- Usuwanie ludzi to zadanie dla inpaintingu sterowanego maską, nie dla edycji promptem. Qwen-Image-Edit
  dostaje tylko zdanie "usuń ludzi" i resyntezuje kadr, więc zostawia rozmytą sylwetkę. LaMa dostaje
  maskę i wypełnia dokładnie ten obszar.
- `diffusers` przypięty na 0.36.0, bo na nim stoją pipeline'y Qwen-Image używane do malowania postaci.
- `BoundingBox` mieszka w `sharedkernel/utils/geometry.py`, bo używają go i `reference_builder`, i `transform`.

## Kolejne kroki, w tej kolejności

1. Sułtan z `quad_probe` trzyma turban, rogi, klejnot i oczy, ciało wymyśla. Faraon trzyma się dzięki
   `appearance`. Ewentualnie dołożyć Faraonowi kadry z boku i przetrenować, jeśli dopisek okaże się za słaby.
2. Wtopić naklejkę: etap `scene` na kompozycie przy niskim `scene_strength`. Rekwizyty i urwane maski
   są załatwione (stan z wieczora 10 października).
3. Pionowe cięcia sylwetki zrobione (przycinanie po głębi i wygaszanie krawędzi renderu, 11 października).
4. Przenieść kurację kart na resztę obsady. `background_remover` przepuszcza kadr, w którym `rembg`
   wyciął postać razem z tłem, a klastry mieszają różne wyglądy tej samej postaci pod jednym slugiem.
   Dopiero czyste karty mają sens jako wejście do kolejnych LoRA.
5. Wytrenować LoRA dla pozostałych postaci tą samą receptą: dwadzieścia ręcznie wybranych kadrów,
   rank 32, 2000 kroków, zapis co 200, wybór okolic kroku 1400.
6. Przeetykietować klastry postaci, których karty nie przedstawiają tej postaci.

## Konwencje w tym repo

Obowiązuje `~/.claude/CLAUDE.md` w całości. Dodatkowo:

- Zero komentarzy w kodzie. Nazwa metody albo wyekstrahowana zmienna zamiast komentarza.
- `from __future__ import annotations` na górze każdego modułu, pełne type hinty łącznie z `-> None`.
- Frozen dataclasses na wszystko, co nie musi mutować. Bez pydantic.
- `unittest`, nie pytest. `tests/` odzwierciedla drzewo źródeł. Nazwy metod czytają się jak zdania.
- Konfiguracja wyłącznie przez `from_config_provider`. Brak wymaganej wartości podnosi `ValueError` od razu.
- Logowanie leniwe, `%s`, nigdy f-stringi w wywołaniu loggera.
- `data/` jest w `.gitignore`. Nic z niego nie trafia do repo.
- Wirtualne środowisko: `.venv/`, zależności w `requirements.txt`.
## Wspólna próba trzech poprawek (SHI-268)

Dopiero po zgodzie na koszt, w osobnym zadaniu, na własnym nowym podzie z kodem po PR #5 i #6.
Wariant `combined` włącza `head_area_mask` i `second_clear` z PR #6 oraz `two_pass_close_up` z PR #5.
Najpierw LaMa usuwa ludzi i ewentualne szare plamy. Oba przebiegi malowania zbliżenia
korzystają z tej samej poszerzonej maski głowy. Domyślnie wszystkie trzy opcje są wyłączone.

Limit **25 USD**. Do kalkulacji przyjmuję maksymalną stawkę 3 USD/h za A100 80 GB razem z dyskiem.
Sprawdź ofertę przed startem. Przy wyższej stawce przelicz plan przed wynajmem.

| Etap | Czas | USD |
| --- | ---: | ---: |
| Synchronizacja, instalacja i pobranie wag raz | 1 h | 3,00 |
| head_area, wszystkie 7 zdjęć na 42 i 7 | 2 h | 6,00 |
| second_clear, tylko bar na 42 i 7 | 35 min | 1,75 |
| two_pass, wszystkie zdjęcia ze zbliżeniami na 42 i 7 | 1 h 45 min | 5,25 |
| **Razem bez opcji** | **5 h 20 min** | **16,00** |
| Opcjonalnie combined, wszystkie 7 na 42 i 7 | 2 h 30 min | 7,50 |
| **Razem z opcją** | **7 h 50 min** | **23,50** |

Przy BiRefNet na CPU komplet 27 osób zajmował ok. godziny na ziarno. Bar to 7 osób,
czyli 2 × 60 × 7/27 ≈ 31 min plus zapas na LaMa i ładowanie. Poza barem nie mamy takiego
ducha pod lampą, więc kolejne 90 min na sam drugi przebieg nie są warte kosztu.
W planie z overlap_new_s42 reguła CloseUpRule wskazuje 9 osób na 4 zdjęciach
(auto, kasyno, winda i bar). Malujemy wszystkie 19 osób z tych zdjęć. PR #5 dodaje
14 kroków do 40 na zbliżenie i dodatkowe kodowanie oraz dekodowanie VAE.
Daje to orientacyjnie 2 × 60 × (19 + 9 × 0,35)/27 ≈ 98 min, a dla combined
2 × 60 × (27 + 9 × 0,35)/27 ≈ 134 min. W tabeli doliczam zapas. To szacunki.

1. Lokalnie sprawdź komplet wejść w data/input, bazę data/output/cleanup_v2/s{42,7}/depicted
   i zaufany zapis kodowania. Sułtan pozostaje iskaren_v1. Bez treningu i ponownego renderu bazy.
   Ustaw POD na alias własnego poda. Z katalogu projektu wykonaj

   ```bash
   export POD
   bash scripts/sync_pod.sh
   src=data/output/overlap_new_s42
   rsync -rlt "$src"/{plan.toml,prompts.pt,masks,depth} "$POD:/root/bombifikator/data/input_encoded/"
   ssh "$POD" 'cd /root/bombifikator && bash scripts/bootstrap_pod.sh'
   ```

2. Na podzie uruchom poniższe polecenia. W tym planie tylko bar ma siedem osób.
   Sprawdź prefiks lokalnie przed startem. Do ostatniego polecenia można dopisać
   `--combined`, jeśli chcemy też sprawdzić współdziałanie poprawek.

   ```bash
   cd /root/bombifikator
   export HF_HOME=/root/hf
   bar=$(grep '^photo_stem =' data/input_encoded/plan.toml | cut -d '"' -f2 | sort | uniq -c | awk '$1 == 7 {print $2}')
   .venv/bin/python -m scripts.run_combined_probe data/input_encoded --bar-prefix "$bar" --minutes 420
   ```

   25 USD wystarcza na 500 min. Domyślne 420 min zostawia 60 min na przygotowanie i 20 na
   odbiór oraz zamknięcie. Po dłuższym przygotowaniu lub wznowieniu podaj pozostałe minuty
   (500 minus cały opłacony czas i 20 min rezerwy). Skrypt nie zarządza podem ani rachunkiem.
   Pilnuj czasu od wynajmu. Skrypt przerywa proces po limicie, a combined zaczyna tylko
   przy ponad 150 min zapasu na oba ziarna. Każdy wariant ma własne cleared i depicted.
   Pobieraj wyniki po każdym etapie. Po utracie poda odtwórz zapisane katalogi na nowym
   podzie w tej samej ścieżce przed wznowieniem z tym samym planem. Gotowe zdjęcia zostaną pominięte.

3. Lokalnie pobierz wyniki, sprawdź komplet i zakończ wynajem własnego poda od razu.
   Potem uruchom ostatnie polecenie na CPU. Tylko próba wyłącza wbudowane czyszczenie
   w depict przez transform.cleanup.during_depict. Powtórka transform cleanup używa
   przełączników danego wariantu. Paski w data/output/combined_probe/compare mają kolejność
   oryginał | cleanup_v2 z tego samego ziarna | oczyszczony wariant. Wszystko zostaje poza Git.

   ```bash
   mkdir -p data/output/combined_probe
   rsync -rlt --exclude depth --exclude prompts.pt "$POD:/root/bombifikator/data/output/combined_probe/" data/output/combined_probe/
   .venv/bin/python -m scripts.combined_strips
   ```

## Wynik wspólnej próby trzech poprawek, 2026-12-28 (SHI-307, SHI-308, SHI-309)

Jeden pod A100 SXM 80 GB, 3 h 28 min, koszt ok. **7,71 USD** z limitu 25 USD. 38 ślepych par
(oryginał | A | B, druga strona to `cleanup_v2` z tego samego ziarna) w `data/output/combined_probe/blind/`,
klucz w `data/output/combined_probe/key/key.toml`, werdykt Designera w SHI-308.

Reguła włączenia: wygrana na zdjęciu, które poprawka celuje, w obu ziarnach 42 i 7; brak przegranej
na grupie `688748737`, parkingu `736044899` i kuchni `784424977`; bez połowicznych wygranych.
**Żadna poprawka jej nie spełnia, więc nic nie włączamy.** Wszystkie trzy przełączniki zostają `false`.

| Zdjęcie | Ziarno | head_area | second_clear | two_pass | combined |
| --- | ---: | :---: | :---: | :---: | :---: |
| winda `685778925` | 42 | przegrana | – | przegrana | przegrana |
| winda `685778925` | 7 | przegrana | – | przegrana | przegrana |
| grupa `688748737` | 42 | przegrana | – | – | przegrana |
| grupa `688748737` | 7 | przegrana | – | – | przegrana |
| bar `689156229` | 42 | przegrana | wygrana | przegrana | przegrana |
| bar `689156229` | 7 | wygrana | przegrana | przegrana | przegrana |
| auto `732243094` | 42 | przegrana | – | przegrana | przegrana |
| auto `732243094` | 7 | remis | – | przegrana | przegrana |
| kasyno `732644391` | 42 | wygrana | – | przegrana | przegrana |
| kasyno `732644391` | 7 | przegrana | – | przegrana | przegrana |
| parking `736044899` | 42 | wygrana | – | – | wygrana |
| parking `736044899` | 7 | wygrana | – | – | wygrana |
| kuchnia `784424977` | 42 | wygrana | – | – | wygrana |
| kuchnia `784424977` | 7 | wygrana | – | – | wygrana |

- **`head_area_mask` odpada.** Przegrywa na windzie, swoim celu, w obu ziarnach i na grupie w obu ziarnach.
  Wygrywa na parkingu i w kuchni, czyli tam, gdzie cięć hełmów nie było. W barze na 7 zamienia szarego
  ducha pod lampą w rozpoznawalnego żołnierza w hełmie (najlepsza zmiana całej próby), ale głowa i ręka
  wiszą bez tułowia. W kasynie na 42 wygrywa rogami Sułtana, a żołnierz za nim znika.
- **`second_clear` odpada.** Duch pod lampą jest na ziarnie 7 i tam przegrywa: w szarej sylwetce wisi
  oderwana dłoń. Wygrana na 42 dotyczy uśmiechu i brody z przodu, nie ducha.
- **`two_pass_close_up` odpada.** Przegrywa wszystkie 8 par na czterech zdjęciach ze zbliżeniami:
  brązowe smugi zamiast twarzy w windzie, ucięte twarze w barze, za duże twarze w kasynie.
- **`combined` odpada.** Przegrywa wszystkie 10 par na zdjęciach z celami i grupę w obu ziarnach.
  Wygrywa tylko na parkingu i w kuchni, tak jak `head_area`, który jest w nim włączony.

Designer pokazałby znajomym tylko parking na 7 i kuchnię na obu ziarnach. Co blokuje resztę (w zwycięskich
wersjach z każdej pary):

- winda: hełmy po lewej przecinają się nawzajem (42), prosta pionowa linia ucina hełm z przodu (7);
- grupa: pionowe cięcia kilku hełmów (42), turban i twarz Sułtana pocięte wzdłuż nakładania się (7);
- bar: czarna dziura zamiast twarzy żołnierza obok Sułtana (42), półprzezroczysty szary duch pod lampą
  albo, z `head_area`, głowa i ręka bez tułowia (7);
- auto: pasażer w żółtym bez głowy na obu ziarnach;
- kasyno: pionowe cięcie zabiera lewą połowę głowy Sułtana (42), Torpeda traci pół twarzy na prostej
  krawędzi (7);
- parking na 42: różowe włosy kończą się poziomym cięciem na tle nieba.

Wspólny wróg to proste cięcia przez głowy i znikające postacie, a nie szare plamy czy kadr zbliżenia.
Następna poprawka powinna celować w granicę maski między nakładającymi się osobami.

Na następny pod: kontener ma limit ok. 14 CPU, a torch widzi 128 rdzeni i ładuje LoRA po 6 min.
Przed renderem ustaw `OMP_NUM_THREADS=14 MKL_NUM_THREADS=14`, wtedy ładowanie trwa poniżej 2 min.

## Proste cięcia głów, 2026-12-28 (SHI-320)

Diagnoza tylko na CPU. Maski odtworzone obecnym kodem z `overlap_old_s{42,7}` (plan, sylwetki, głębia),
kontury narysowane na `cleanup_v2`. Nakładki i tabela w `data/output/overlap_cut_probe/` (`table.md`,
`*_overlay.jpg`: grube linie to pas zapasu na hełm, cienkie to sylwetka po wzroście, prostokąty to okno i głowa).

- **Każde pionowe cięcie z oceny SHI-308 leży na kolumnie `head.left` albo `head.right`.** Źródło to linia
  `headroom[:, head.left:head.right] = raised[...]` w `paint_mask`. Pas to cała sylwetka podniesiona
  o `headroom_ratio`, przycięta do kolumn głowy. Podniesione barki wypełniają więc te kolumny także przy
  twarzy i szyi, a maska ma tam pionowe boki. Winda: maska osoby 0 na x=354 tnie hełm osoby 4 (42),
  ta sama kolumna tnie przedni hełm (7). Grupa: boki hełmów to kolumny głów (42), turban i twarz Sułtana
  na x=670 (7). Kasyno: lewa połowa głowy Sułtana na x=999, cięcie jest już przed `cleanup` (42),
  twarz Torpedy na x=458 (7).
- **Parking na 42: poziomego cięcia nie robi maska.** Góra maski jest zaokrąglona, okno zaczyna się
  100 px wyżej, a włosy kończą się ok. 15 px wewnątrz maski, więc tę linię rysuje sam model. Pionowe
  cięcie włosów z lewej to znowu `head.left`.
- **Odrzucone podejrzenia.** `owned_by_nearer` nie dokłada ani jednego piksela prostej krawędzi. `cleanup`
  w grupie nic nie zmienia, a w windzie nie dotyka kolumn cięcia. Okno nie ucina żadnej maski: przy obu
  wariantach 0 pikseli maski leży poza oknem, więc brzeg okna nie robi prostego brzegu matte.
- **`matted` tylko przenosi prosty brzeg maski, ocena zastępcza.** Matte z BiRefNet nie były zapisywane,
  więc wklejenie szacuję z gotowego renderu: piksele różne od `cleared/` o ponad 30 (suma kanałów) w masce
  osoby, minus maski osób bliższych (`*_paste_proxy_run15.jpg`, grube kontury). To tylko przybliżenie: łączy
  matte, rozmycie brzegu i to, co narysował model. W kasynie na 42 tak liczony brzeg wklejenia Sułtana biegnie
  dokładnie po kolumnie x=999. W strefach głów dalszych osób proste odcinki od 15 px leżą na prostym brzegu
  maski w grupie 67 z 67 (42) i 56 z 79 (7), w kasynie 76 z 98 i 112 ze 170, w windzie 53 ze 190 i 63 ze 175.
  Reszta to brzeg poza prostą krawędzią maski: matte albo kreska modelu, tego nie rozdzielę bez zapisanych
  matte. Zaokrąglona maska nie gwarantuje więc zaokrąglonego wklejenia, gdy matte samo ma prosty brzeg
  i pokrycie przekroczy `min_matte_coverage`.
- **Przełącznik `rounded_headroom` w `[transform.depth_painting]`, domyślnie `false`.** Pas to podniesiona
  sylwetka przycięta kopułą (`head_dome`) zamiast kolumn. To elipsa najszersza na górze głowy, szeroka
  na głowę. Sięga w górę o zapas plus pół głowy, a w dół o pół głowy. Dla płaskiej ramki, np. przy braku
  głowy, sięga w dół co najmniej o pół szerokości. Boki są łukami, a pod połową głowy pas nic nie dodaje.
  To nie jest wypełniony prostokąt (`head_area_mask`), nie przycina zapasu na dalszej sylwetce (SHI-171)
  i nie poszerza maski. Wyłączony daje maski bajt w bajt jak `origin/main` (testy i 27 masek z danych).
  Włączenie: `BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_ROUNDED_HEADROOM=true`.
- **Liczby na zapisanych maskach** (te same maski dla obu ziaren, przed → po). Prosty odcinek to brzeg
  maski w jednej kolumnie albo jednym wierszu na co najmniej N pikseli, bez brzegu zdjęcia. Strefa głowy
  to ramka głowy z planu (bez głowy: górne 20% ramki osoby) poszerzona o `head_side_ratio` z każdej strony
  i podniesiona o zapas `headroom_ratio`, do dołu głowy. Liczę brzegi maski każdej osoby w strefach głów
  osób malowanych wcześniej, osobno w strefie jej własnej głowy, a osobno w całych maskach dalszych osób.

  | Zdjęcie | głowy dalszych, N=15 | głowy dalszych, N=40 | własna głowa, N=15 | własna głowa, N=40 | całe dalsze maski, N=15 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | winda | 68 → 68 | 0 → 0 | 907 → 473 | 660 → 88 | 531 → 436 |
  | grupa | 139 → 77 | 111 → 0 | 1257 → 676 | 944 → 77 | 1136 → 1007 |
  | kasyno | **116 → 134** | 13 → 0 | 1051 → 455 | 697 → 42 | 610 → 457 |
  | parking | 0 → 0 | 0 → 0 | 283 → 135 | 253 → 0 | 0 → 0 |
  | kuchnia | 0 → 0 | 0 → 0 | 461 → 230 | 374 → 140 | 0 → 0 |
  | bar | 30 → 30 | 0 → 0 | 1470 → 600 | 1088 → 107 | 538 → 324 |
  | auto | 46 → 17 | 0 → 0 | 232 → 102 | 176 → 46 | 28 → 28 |

  Kasyno przy N=15 jest gorsze. Kopuła zabiera 85 ze 116 pikseli kolumny x=999 w głowie Sułtana, ale odsłania
  103 piksele jego własnej sylwetki z `encode` na x≈1035–1045. Ta krawędź przesuwa się o 45 px na 280 wierszy,
  więc przy N=15 liczy się jako prosta, a stara kolumna ją zakrywała. Przy N=40 zostaje 0. Czy model zrobi
  z niej cięcie, pokaże dopiero render. W windzie cięcie hełmu osoby 4 leży poniżej jej strefy głowy
  (głowy nie znaleziono, strefa to górne 20% ramki), więc strefa go nie łapie, łapią je liczby własnej głowy
  osoby 0. Maska kuchni zmienia się o 0,2%, parkingu o 1,4%, reszta do 6,8% (kasyno, osoba 2).
- **Sprawdzone na renderze i odrzucone**, wynik w sekcji „Wynik próby `rounded_headroom`” niżej.

## Wynik próby `rounded_headroom`, 2026-12-28 (SHI-322, SHI-323)

Jeden pod A100 SXM 80 GB (`p50ij8o0zjbdrn`), 7 zdjęć na ziarnach 42 i 7 z
`BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_ROUNDED_HEADROOM=true`, reszta przełączników jak na `main` (wyłączone),
`CLEANUP_DURING_DEPICT=false`, potem `transform cleanup` lokalnie z tym samym przełącznikiem. Źródło jak
w SHI-307: plan, maski, głębia i prompty z `data/output/overlap_new_s42`. Render 25 min na ziarno, przygotowanie
podu 12 min. **Koszt: ok. $2,67** (1 h 12 min × $2,2178/h, GPU $2,19 + dysk $0,0278), limit był $10.
Wyniki w `data/output/rounded_probe/`: `cleaned_s{42,7}`, paski `compare/` (oryginał | `cleanup_v2` |
rounded), ślepe `blind/` (oryginał | A | B), klucz `key/key.toml`, werdykt Designera w SHI-323.

Reguła włączenia: wygrana na windzie, grupie i kasynie w obu ziarnach; brak przegranej na grupie, parkingu
i kuchni; bez połowicznych wygranych (cięcie znika tylko częściowo). **Nie spełnia jej, więc
`rounded_headroom` zostaje `false`.** Winda: remis na 42 i przegrana na 7. Kasyno: przegrana na 7.
Parking: przegrana w obu ziarnach. Grupa i kasyno na 42 to wygrane, ale połowiczne.

Wynik z punktu widzenia `rounded_headroom` (strona odczytana z klucza). Kolumna „cięcie” to ocena Designera
dla całej pary, w większości przypadków opisuje obie strony.

| Zdjęcie | Ziarno | Wynik | Cięcie | Dlaczego (Designer) |
| --- | ---: | :---: | --- | --- |
| winda `685778925` | 42 | remis | zostaje | w obu pionowe cięcie lewego hełmu i pas zdjęcia przez prawą twarz |
| winda `685778925` | 7 | przegrana | zostaje | `cleanup_v2` ma czystsze ręce środkowej postaci, rounded zostawia ducha dłoni; obie tną górne hełmy |
| grupa `688748737` | 42 | wygrana | częściowo | kopuła tylnego hełmu i więcej różowych włosów; hełm uśmiechniętej postaci traci prawie pół szerokości |
| grupa `688748737` | 7 | wygrana | częściowo | wraca łuk środkowego hełmu; najwyższy tylny hełm dalej płaski u góry, lewy brzeg Sułtana ucięty |
| kasyno `732644391` | 42 | wygrana | częściowo | więcej lewego oka Sułtana; turban dalej kończy się pionowo, postać za nim to broda i kawałek hełmu |
| kasyno `732644391` | 7 | przegrana | zostaje | `cleanup_v2` ma wyraźniejsze zielone oczy; prosty szew przez turban i usta |
| parking `736044899` | 42 | przegrana | częściowo | `cleanup_v2` ma więcej różowych włosów przy szyi; lewa strona włosów i twarzy kończy się nagle |
| parking `736044899` | 7 | przegrana | brak | `cleanup_v2` ma pełniejsze włosy i ciągłą koronę |
| kuchnia `784424977` | 42 | wygrana | częściowo | naturalniejszy lewy łuk hełmu; wizjer dalej kończy się nagle |
| kuchnia `784424977` | 7 | remis | brak | w obu czysty hełm, dłonie i poza |
| bar `689156229` | 42 | przegrana | zostaje | rounded zostawia długie włosy ze zdjęcia pod tylnym lewym hełmem |
| bar `689156229` | 7 | wygrana | zostaje | więcej tylnej lewej postaci; `cleanup_v2` ma szarą półprzezroczystą postać pod hełmem |
| auto `732243094` | 42 | wygrana | zostaje | znika ciemna plama za rogiem; w obu tylna postać bez głowy, oko Sułtana ucięte |
| auto `732243094` | 7 | remis | zostaje | w obu postać w żółtym prawie bez głowy, broda z przodu zlewa się z Sułtanem |

Razem 6 wygranych, 5 przegranych, 3 remisy. Designer pokazałby znajomym tylko 4 z 14 lepszych wyników:
grupa na 7, kuchnia w obu ziarnach i parking na 7 (tam lepszy jest `cleanup_v2`).

- **Kopuła pomaga tam, gdzie cięcie robiła sama maska, ale go nie usuwa.** Na grupie wraca łuk hełmów
  w obu ziarnach, w kasynie na 42 więcej oka Sułtana. Turban dalej kończy się pionowo, a hełmy tracą
  szerokość. To pasuje do ostrzeżenia z SHI-320: część prostego brzegu robi matte albo sam model,
  nie maska.
- **Winda się nie poprawia.** Cięcie hełmu osoby 4 leży poniżej jej strefy głowy (głowy nie znaleziono),
  więc kopuła go nie dotyka.
- **Parking przegrywa w obu ziarnach.** Maska zmienia się tu o 1,4%, a i tak `cleanup_v2` ma pełniejsze
  włosy. Przy tak małej zmianie to może być też szum ziarna, ale reguła nie dopuszcza przegranej.

Wady, które zostają na następny krok:

- winda: pionowe cięcie lewego hełmu, pas zdjęcia przez prawą twarz, ucięte górne hełmy (obie strony,
  oba ziarna), duży turkusowy płat pod spodem na 7;
- grupa: hełm uśmiechniętej postaci traci prawie pół szerokości (42), najwyższy tylny hełm płaski u góry
  i ucięty lewy brzeg Sułtana (7);
- kasyno: turban kończy się pionowo, postać za Sułtanem to broda i kawałek hełmu (42), prosty szew przez
  turban i usta tam, gdzie nakłada się tylna postać (7);
- auto: postać w żółtym bez głowy na obu ziarnach, broda z przodu zlewa się z Sułtanem;
- bar: ucięte góry hełmów, szara półprzezroczysta postać albo włosy ze zdjęcia pod tylnym lewym hełmem;
- parking na 42: lewa strona włosów i twarzy kończy się nagle;
- kuchnia na 42: wizjer kończy się nagle.

Następna poprawka nie powinna już ruszać pasa zapasu nad głową. Do sprawdzenia zostaje brzeg matte BiRefNet
i wklejenie między nakładającymi się osobami. Bez zapisanych matte z `depict` nie da się oddzielić prostego
brzegu matte od kreski modelu, więc najpierw trzeba je zapisywać.

## Diagnostyka cięć w `depict` (SHI-455)

W `<output_dir>/depict_debug/<nazwa zdjęcia bez rozszerzenia>/` każda malowana osoba ma własny zestaw plików.
W prefiksie `r00_p3` liczba po `r` oznacza kolejność malowania od zera, a po `p` indeks osoby z planu.
`_window.png` to surowe okno z modelu, a `_matte.png` to kanał alfa BiRefNet w rozmiarze tego okna.
`_mask.png` pokazuje maskę malowania, a `_kept.png` obszar wybrany do wklejenia przed zmiękczeniem krawędzi.
Obie maski mają rozmiar zdjęcia. Plik `r00_p3.toml` podaje położenie i wymiary okna na zdjęciu oraz wymiary renderu.
Zapis można wyłączyć przez `save_debug = false` w `[transform.depth_painting]`.

## Kolejność malowania w `depict` (SHI-468)

Domyślnie `paint_order = "farthest_first"` w `[transform.depth_painting]`. Ustawienie `"nearest_first"`
włącza wariant odrzucony po próbie na podzie. Najpierw malujemy najbliższą osobę.
Przy kolejnych osobach chronimy piksele wycięte przez BiRefNet, nawet gdy z powodu słabego pokrycia
wkleiliśmy całą maskę. Wspólne piksele sylwetek nadal przypadają bliższej osobie.

Przy `save_debug = true` w `<output_dir>/depict_debug/<nazwa zdjęcia bez rozszerzenia>/` plik `order.toml`
podaje kolejność i pary nakładających się masek. Dla każdej osoby `_protection.toml` zawiera pomiary
i informację o pominięciu. Obok leżą maski przed i po odjęciu chronionych pikseli, obszar chroniony,
siatki blokad i pól mieszanych dla kolejnych przebiegów oraz alfa po rozmyciu w rozmiarze wycinka zdjęcia
(`_alpha.npy`).

## Wynik próby nearest_first, 2026-12-30 (SHI-469, SHI-470)

**Odrzuciliśmy `nearest_first`.** Do pokazania było 0 z 7 zdjęć. W ślepej ocenie wariant wygrał 2 pary,
przegrał 10 i zremisował 2. Zostaje `paint_order = "farthest_first"`. Nie powtarzamy płatnej próby.

**Reguła ustalona przed próbą (SHI-454).** Do pokazania miało się nadawać co najmniej 5 z 7 zdjęć.
Wystarczyło jedno ziarno na zdjęcie. Kuchnia, grupa i parking musiały nadawać się do pokazania
i co najmniej zremisować z wersjami wybranymi przed próbą. Dla każdego dodatkowego zdjęcia trzeba było wskazać,
która wada znikła. Wszystkie zaplanowane postacie musiały być rozpoznawalne i naturalnie się zasłaniać.
Widoczny szew, płaska łata albo brak osoby wykluczały zdjęcie. Samo skrócenie cięcia nie wystarczało.

**Przebieg.** RunPod `2k0swmgvqgwdwy`, A100 SXM 80 GB, od 23:26 UTC 29 grudnia do ok. 00:41:55 UTC
30 grudnia. Po 75 min 55 s usunęliśmy pod. Koszt z czasu pracy i stawki 2,2178 USD/h to ok. 2,81 USD
z limitu 4 USD (100 min). Kod z `4c31e9e`, plan, maski, głębia i prompty z `data/output/overlap_new_s42/`.
Na podzie zapisaliśmy diagnostykę bez czyszczenia w trakcie malowania. Potem na CPU wykonaliśmy
`transform cleanup` z domyślnymi ustawieniami.

- `nearest_first` na 7 zdjęciach, po 27 osób na ziarno. Ziarno 42 zajęło 24 min 38 s, a 7 zajęło 24 min 41 s.
- `farthest_first` na tym samym podzie, ziarno 42, winda, kasyno, grupa i kuchnia. Razem 16 osób w 14 min 1 s.

**Ślepa ocena.** Przy oryginale były dwie wersje w losowej kolejności. Najpierw ocena każdej z osobna
w pełnym rozmiarze, potem wybór lepszej. Klucz otworzyliśmy po zapisaniu wszystkich 14 ocen.
Dla kuchni i parkingu punktem odniesienia było `cleanup_v2/s7`, dla grupy `rounded_probe/cleaned_s7`.
**Żadna z tych trzech wersji nie przeszła surowej oceny w pełnym rozmiarze.** Na pozostałych zdjęciach
porównywaliśmy z `cleanup_v2` na tym samym ziarnie. Tabela podaje wynik `nearest_first`.

| Zdjęcie | Ziarno | Wynik | Powód |
|---|---:|---|---|
| Winda | 42 | Przegrana | W obu wersjach pękają górne hełmy. W nowej dochodzi grafitowa łata wokół najniższej głowy. |
| Winda | 7 | Przegrana | W obu zostaje zielona łata. W nowej z tylnego żołnierza zostają paski. |
| Grupa | 42 | Przegrana | Pionowe cięcie przez hełm uśmiechniętego żołnierza. W starej wersji tylny hełm jest spłaszczony. |
| Grupa | 7 | Przegrana | Obie spłaszczają tylny hełm. W nowej znikają stopy Sułtana i rozpada się mundur po prawej. |
| Kasyno | 42 | Przegrana | Znika osoba za Sułtanem. W starej wersji zostaje choć kawałek brody. |
| Kasyno | 7 | Przegrana | Obie tną twarz Torpedy. W nowej dochodzą biała obwódka i czarne plamy wokół oczu. |
| Parking | 42 | Przegrana | Przez uchwyt walizki w obu widać prawdziwe spodnie. Nowa tnie też włosy i oko. |
| Parking | 7 | Remis | W obu widać nogawkę ze zdjęcia i uciętą żółtą goleń. |
| Kuchnia | 42 | Przegrana | Stara ucina prawy brzeg hełmu. Nowa przecina wizjer z lewej i gubi kontur łokcia. |
| Kuchnia | 7 | Remis | W obu dłoń trzyma przedmiot, ale pionowe cięcie urywa prawy kontur hełmu. |
| Bar | 42 | Przegrana | Zostaje prawdziwe przedramię, oczy są zniekształcone. W starej jest wcięcie w hełmie pochylonego gracza. |
| Bar | 7 | Wygrana | W starej pochylony gracz prawie znika. W nowej zostają osobne kawałki twarzy. |
| Auto | 42 | Wygrana | Torpeda w obu jest bez głowy. Nowa zachowuje oba zielone oczy, ale przecina usta z przodu. |
| Auto | 7 | Przegrana | W obu znika tylna głowa. Nowa dodaje zielony panel i drugi klejnot. |

**Co wiemy po tej próbie**

- W 70 krokach zmieniło się 0 chronionych pikseli RGB. Nikogo nie pominięto z powodu pustej maski.
  Na ziarnach 42 i 7 ochrona zmniejszyła po 14 masek. Ubyło odpowiednio 136 228 i 129 948 pikseli,
  w tym 23 502 i 16 616 w prostokątach głów. W kasynie u osoby 2 ubyło tam 19 032 ze 180 683 pikseli
  (10,5%) na 42 i 12 105 na 7. Pól mieszanych na siatce latentów było 986 i 975. Przy `farthest_first`
  nie było pól mieszanych ani ubytku maski.
- W kasynie BiRefNet wyciął za mało i do wklejenia poszła cała maska osoby 3 na obu ziarnach
  (pokrycie 0% i 0,7%). Przy `farthest_first` stało się to u osób 2 i 3 (5,2% i 0%).
- W kuchni na ziarnie 42 porównaliśmy obie kolejności na tym samym podzie. Plan i maski były zgodne.
  W `cleared/` różniło się 0,95% pikseli, najwyżej o 1 na kanał, łącznie o 3. W wyniku przed i po
  czyszczeniu średnia różnica bezwzględna wyniosła 0,4055 (PSNR 38,74 dB). Różniło się 15,8% pikseli,
  w 0,65% suma różnic bezwzględnych RGB przekroczyła 30. Poza oknem nie było różnic. Przyczyny nie znamy.
- Dorian obejrzał dwie osoby malowane jako pierwsze na ziarnie 42 w
  `data/output/nearest_probe/nearest_first_s42/depict_debug/` (kasyno `r00_p0`, winda `r00_p1`).
  Na tym etapie nic nie jest jeszcze chronione i nikt nie zdążył zamalować postaci. W obu przypadkach
  cięcie widać już w `_window.png`, surowym obrazie z modelu. Biegnie po brzegu maski malowania.
  W kasynie turban i lewe oko kończą się na lewym brzegu maski głowy.
  W windzie góra hełmu urywa się na łuku maski. Według Doriana można tu wykluczyć wpływ matte,
  wklejania i kolejności malowania.
- **Hipoteza po obejrzeniu dwóch osób.** Postać może potrzebować szerszej głowy niż człowiek na zdjęciu,
  a model nie maluje poza maską. Nie mierzyliśmy, ile cięć widać już w oknie modelu, a ile pokrywa się
  z brzegiem matte. [Szerszą maskę (0,04)](#szersza-maska) i [osobne warstwy (`layered_v1`)](#osobne-warstwy)
  już sprawdziliśmy i odrzuciliśmy. Ta obserwacja nie uzasadnia kolejnej próby.

Prywatne pliki są w `data/output/nearest_probe/`. Katalogi `nearest_first_s42/`, `nearest_first_s7/`
i `farthest_first_s42/` zawierają wyniki i `depict_debug/`. Wersje po czyszczeniu mają przedrostek
`cleaned_`. Paski do oceny są w `blind/`, klucz w `key/key.toml`, a pomiary w `repro/post_report.json`.

## Zapas na nakrycie głowy postaci (SHI-713)

W `[transform.depth_painting]` przełącznik `character_headgear_mask` jest domyślnie wyłączony.
Po włączeniu (`BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_CHARACTER_HEADGEAR_MASK=true`) dokładamy elipsę
nad brodą z `found_head`. W tabeli `headgear` są szerokość i wysokość głowy w nakryciu względem twarzy
z kart Bomby, Sułtana i Faraona. Zapas omija bliższe sylwetki. Torpeda zostaje bez zmian.
Przy osobnym `cleanup` ustaw ten sam przełącznik co przy `depict`.

`python -m scripts.headgear_mask_report` czyta przebiegi z `data/output/**/depict_debug`.
W trzech przebiegach `nearest_probe` 24 374 ze 107 958 pikseli postaci na brzegu maski trafiło
do wnętrza nowej maski (22,58%). Na `nearest_first_s42` w kasynie dla osoby 0 to 59,62%,
w windzie dla osoby 1 to 45,24% (głowa szacowana). To pomiar miejsca na rysunek. Nie wiemy jeszcze,
czy model domaluje brakujące fragmenty.

Ślepa próba na świeżym podzie po zwykłej synchronizacji i przygotowaniu modeli, z katalogu repozytorium.
Na początek lokalnie w WSL, potem na podzie, na końcu znowu lokalnie w osobnej kopii z `data/input`.
Katalog wyników musi być nowy. Do oceny idzie tylko `blind/`, klucz zostaje w `key.toml`.

```bash
src=data/output/overlap_new_s42
ssh runpod 'mkdir -p /root/bombifikator/data/output/overlap_new_s42'
rsync -rlt "$src"/{plan.toml,masks,depth,prompts.pt} runpod:/root/bombifikator/data/output/overlap_new_s42/
ssh runpod 'cd /root/bombifikator && .venv/bin/python -m scripts.run_headgear_probe render'
mkdir -p data/output/headgear_probe
rsync -rlt --exclude depth --exclude prompts.pt --exclude depict_debug runpod:/root/bombifikator/data/output/headgear_probe/ data/output/headgear_probe/
.venv/bin/python -m scripts.run_headgear_probe blind
```

## Edycja całej osoby z obrazkiem postaci (SHI-714)

Przełącznik `enabled` w `[transform.edit_painting]` jest domyślnie wyłączony. Po włączeniu
(`BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_ENABLED=true`) `transform depict` nie maluje Qwen-Image z głębią,
tylko daje każdą osobę od najdalszej do `Qwen/Qwen-Image-Edit-2511`. Model dostaje okno prawdziwego
zdjęcia z człowiekiem, bez LaMa, i obrazek postaci jako drugi obraz. Polecenie podaje `appearance`.
Latenty poza maską osoby poszerzoną o `area_growth_ratio` co krok wracają do oryginału, tak jak
w `QwenDepthPainter`. Wklejamy maskę z `paint_mask` i te kawałki wycięcia BiRefNet, które jej dotykają
i mieszczą się w poszerzonej masce. Hełm może więc wyjść poza maskę. `cleared/` z LaMa służy tylko
do `cleanup`. Poprzednie podejście z Edit-2509 (sekcja z 31 sierpnia) dostawało całe zdjęcie bez maski
i karty jako strukturę. Tu postać jest podmiotem, a kompozycję trzyma maska.

- **Dlaczego 2511** (strony sprawdzone 2026-12-31): Apache 2.0, kilka obrazów wejściowych, ten sam
  transformer co `Qwen/Qwen-Image` (60 warstw, 24 głowy), więc nasze LoRA się wczytują
  (`use_character_loras`, domyślnie `false`, bez sprawdzenia jakości). Wymaga `diffusers>=0.37.0`,
  bo 0.36.0 nie zna `zero_cond_t` z konfiguracji transformera. FLUX 3 Image Klein nie trzyma maski
  i nie przyjmie naszych LoRA. FLUX 3.1 Image przez API kosztuje 0,015–0,03 USD za obraz, ale też bez LoRA.
  Warunki BFL z 4 sierpnia 2026 pozwalają na prywatny użytek wyników i dają nam do nich prawa
  (`bfl.ai/legal/developer-terms-of-service`), ale BFL może uczyć modele na wysłanych zdjęciach i wynikach
  (`bfl.ai/legal/flux-api-service-terms`, 2(b)), a na każdą rozpoznawalną osobę trzeba mieć zgodę.
  Dlatego API to tylko awaryjna droga, nie domyślna.
- **Obrazek postaci** bierzemy z tabeli `[transform.edit_painting.references]`, a gdy postaci tam nie ma,
  z pierwszej karty z `manifest.toml` w `data/references/cards/<slug>`. Karty `sultan-kosmitow` dalej
  przedstawiają postać w czarnym turbanie, tak samo lokalny `single_iskaren_clean/iskaren_00.png`.
  Dla Sułtana bierzemy `data/training/iskaren_v2/iskaren_00.png`.
- **Środowisko poda.** `bootstrap_pod.sh` przyjmuje `DIFFUSERS_VERSION`, `EDIT_MODEL_ID` i `BASE_MODEL_ID`.
  Pusty `BASE_MODEL_ID` pomija pobieranie Qwen-Image. Bez tych zmiennych instaluje to samo co dotąd.
  `sync_pod.sh` zostaje bez zmian, obrazki z tabeli `references` wysyła osobno `sync_edit_references.sh`.

W ślepej próbie użyliśmy tych samych 7 zdjęć i planu z `overlap_new_s42` oraz ziaren 42 i 7.
Punktem odniesienia jest `cleanup_v2`, bo przy wyłączonych przełącznikach domyślne maski się nie zmieniły.
Najpierw lokalnie w WSL, potem na podzie, na końcu znowu lokalnie:

```bash
export POD="${POD:-runpod}"
bash scripts/sync_pod.sh
bash scripts/sync_edit_references.sh
src=data/output/overlap_new_s42
ssh "$POD" 'mkdir -p /root/bombifikator/data/input_encoded'
rsync -rlt "$src"/{plan.toml,masks,depth} "$POD:/root/bombifikator/data/input_encoded/"
ssh "$POD" 'cd /root/bombifikator && DIFFUSERS_VERSION=0.37.0 BASE_MODEL_ID= EDIT_MODEL_ID=Qwen/Qwen-Image-Edit-2511 bash scripts/bootstrap_pod.sh'
```

```bash
cd /root/bombifikator && export HF_HOME=/root/hf
.venv/bin/python -m scripts.run_edit_probe data/input_encoded --minutes 150
```

```bash
mkdir -p data/output/edit_probe
rsync -rlt --exclude depth "$POD:/root/bombifikator/data/output/edit_probe/" data/output/edit_probe/
.venv/bin/python -m scripts.edit_strips data/output/overlap_new_s42 --shuffle-seed 2611
```

Paski (oryginał | A | B) są w `data/output/edit_probe/blind/`, klucz w `key/key.toml`.
Skrypt pomija gotowe ziarna, a po `--minutes` z brakującymi zdjęciami kończy się błędem. Paski powstają
tylko wtedy, gdy oba ziarna i `cleanup_v2` mają wszystkie zdjęcia z planu. Szacunek: 54 edycje po ok. 80 s
(A800, 40 kroków z CFG), pobranie 57,7 GB, razem ok. 2 h 20 min na A100 SXM za 2,19 USD/h, ok. 5,2 USD.

## Wynik próby edycji całej osoby (2026-12-31, SHI-751, SHI-752, SHI-753)

**Edycja przegrała z `cleanup_v2` w ślepej próbie.** Qwen-Image-Edit-2511 z jednym obrazkiem postaci,
bez LoRA, wygrał 3 pary na 14 i przegrał 11, bez remisów (7 zdjęć, ziarna 42 i 7). Pod pracował
123,18 min, co przy stawce z dyskiem dało 4,55 USD.

- **Do pokazania** po edycji był tylko parking (1 z 7 zdjęć przy wymaganych 5). Na obu ziarnach
  spod uchwytu walizki zniknęła prawdziwa nogawka. Trzecią parę edycja wygrała w aucie na ziarnie 42,
  ale za Sułtanem została połowa sylwetki człowieka w okularach. Z `cleanup_v2` do pokazania była tylko kuchnia,
  też na obu ziarnach.
- **Przesądziła kompozycja.** Postacie dało się rozpoznać, ale w 11 z 14 wyników model nie zamalował
  całej osoby. W masce zostawiał prawdziwą twarz, dłoń albo ubranie lub malował płaską białą albo
  szarą plamę. W kuchni na ziarnie 42 przez hełm prześwitywała szafka, a na 7 wokół postaci została
  biała obwódka i na rurze prawdziwa dłoń. `enabled` w `[transform.edit_painting]` zostaje wyłączony.

## Co zostaje z człowieka po edycji (SHI-765)

`python -m scripts.edit_residue_report data /var/tmp/SHI-765` wypisuje raport i zapisuje tam
`edit_residue.json`. Oba wyniki mierzymy na tych samych maskach edycji z planu `overlap_new_s42`.
Sumujemy piksele 27 osób na dwóch ziarnach, więc wspólny fragment masek liczy się dla każdej osoby.
Mamy tylko końcowe zdjęcia. Nie widać, co nadpisała kolejna postać.

- Przy średniej bezwzględnej różnicy RGB poniżej 12 z 255 w oknie 7×7 edycja zachowała **12,41%**
  maski, a `cleanup_v2` **5,13%**. W prostokącie głowy 15,92% i 4,91%, poza nim 11,26% i 5,20%.
  Po poszerzeniu o `area_growth_ratio` 0,06 wychodzi 17,22% i 13,85%. Sam pierścień ma 43,13% i 60,80%,
  bo zostaje w nim też tło. Na samej sylwetce jest 10,28% i 2,48%, bez windy 5,57% i 2,49%.
- W pasie 7 px od brzegu maski jest 22,14% i 22,29%, w środku **11,84% i 4,12%**. W poszerzeniu
  edycja zachowuje 47,71% na mieszanych polach siatki 16×16 i 15,25% na pełnych. W samej masce
  to 16,13% i 12,40%. Mieszane pola obejmują tylko 16 776 z 19 132 024 pikseli maski i model może
  je zmieniać. Osłabienie przywracania tła ma małe szanse pomóc.
- Gdy sylwetka zajmuje mniej niż 30% okna, zostaje 19,16% maski, przy większym wypełnieniu 11,23%.
  Poniżej 10% powierzchni zdjęcia zostaje 13,89%, od 10% wzwyż 11,76%. Bomba 15,87%, Sułtan 8,20%,
  Torpeda 4,41%. Faraona w planie brak. Wszystkie osoby w windzie dostały Bombę, więc trudno oddzielić
  wpływ obrazka postaci od zdjęcia.
- Płaska biel i szarość (jasność ≥100, rozstęp kanałów ≤15, odchylenie jasności ≤4 w 7×7) zajmują
  18,88% maski po edycji i 20,52% w `cleanup_v2`. Na wycinkach z windy próg różnicy łapie twarz
  w okularach i twarz nad brodą na ziarnie 7. Próg płaskości łapie też białe mundury obok plamy.
- **Jedna próba na później.** Podać edycji okno z `cleared/` po LaMa, zachowując już namalowane postacie.
  Model odtwarza człowieka głęboko w masce, gdzie nadal widzi go na wejściu. To hipoteza, bo między
  metodami zmienia się też model. Szacujemy szansę usunięcia głównej wady na 2 z 7 zdjęć (grupa i bar,
  gdzie zostały twarze i ubrania). W windzie, aucie i kuchni zostają jeszcze plamy lub prześwity,
  w kasynie zlane sylwetki. Nawet z udanym parkingiem nie liczymy na 5 z 7 do pokazania.

## Próba edycji po usunięciu ludzi przez LaMa (SHI-766)

W `[transform.edit_painting]` opcja `use_cleared_input = false` zostawia oryginał na wejściu.
Po włączeniu zaczynamy od zdjęcia z `cleared/`. Każda kolejna osoba widzi już namalowane postacie.
Maski, kolejność i prompty zostają te same. Bez człowieka w oknie model może zgubić jego pozę.

Na obu ziarnach sprawdzamy przede wszystkim grupę i bar (czy znikają twarze i ubrania).
W windzie i aucie szukamy resztek osób w okularach, w kuchni dłoni na rurze. Plamy i prześwity
mogą zostać, podobnie jak zlane postacie w kasynie. Na parkingu sprawdzamy, czy nadal nie widać
nogawki pod uchwytem walizki. To przewidywania przed próbą.

27 osób × 2 ziarna (42 i 7) × ok. 124 s daje ok. 112 min samych edycji. W SHI-751 pod pracował
ok. 123 min, czyli 4,55 USD przy 2,2178 USD/h za A100 z dyskiem. Na świeżym podzie trzeba doliczyć
czas pobierania modelu (ok. 57,7 GB) po tej samej stawce. Limit `--minutes 150` daje zapas na
wahania czasu edycji. Obejmuje oba ziarna, nie obejmuje przygotowania poda i nie wyłącza go.

Po zgodzie na koszt w osobnym zadaniu, lokalnie w WSL na świeżym podzie z aliasem `runpod` wykonaj
poniższe polecenia. Po pobraniu wyników wyłącz pod przed oceną.

```bash
export POD=runpod
bash scripts/sync_pod.sh
bash scripts/sync_edit_references.sh
src=data/output/overlap_new_s42
ssh "$POD" 'mkdir -p /root/bombifikator/data/input_encoded'
rsync -rlt "$src"/{plan.toml,masks,depth} "$POD:/root/bombifikator/data/input_encoded/"
ssh "$POD" 'cd /root/bombifikator && DIFFUSERS_VERSION=0.37.0 BASE_MODEL_ID= EDIT_MODEL_ID=Qwen/Qwen-Image-Edit-2511 bash scripts/bootstrap_pod.sh'
ssh "$POD" 'cd /root/bombifikator && HF_HOME=/root/hf BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_USE_CLEARED_INPUT=true .venv/bin/python -m scripts.run_edit_probe data/input_encoded --minutes 150'
out=data/output/edit_probe/cleared_input
mkdir -p "$out"
rsync -rlt --exclude depth "$POD:/root/bombifikator/$out/" "$out/"
BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_USE_CLEARED_INPUT=true .venv/bin/python -m scripts.edit_strips "$src" --baseline data/output/cleanup_v2 --shuffle-seed 766
```

W `$out/blind/` powstaje 14 pasków (oryginał | A | B). Klucz `$out/key/key.toml` otwórz po ocenie.
W kluczu `edit` oznacza edycję po LaMa. Osobny katalog chroni wyniki SHI-751 przed nadpisaniem.

## Serwis i apka na Androida, 2026-12-31

Strona: https://bombifikator.dorian-kucharsky.workers.dev. Tylko dla Doriana, wejście tajnym linkiem.
Klucz powstaje na serwerze w pliku `access_key` na wolumenie `bombifikator-photos`. Nie trafia do repo ani do APK.

- `service/` działa na Modal. Pod budzi się przy pierwszym zdjęciu i zasypia po 5 minutach bezczynności.
  Pobudka z ładowaniem modeli trwa ok. 1,5 do 2,5 minuty, potem jedna osoba ok. 25 do 35 sekund.
  Pamięć GPU dochodzi do 80 GB, dlatego karty 80 GB odpadają. Zostają RTX PRO 6000 i zapasowo H200.
- `web/` to Worker na Cloudflare: strona i przekazywanie `/api` do Modal. `android/` to apka wokół tej strony.
- **Jedna osoba na zdjęciu:** serwis włącza `head_area_mask` i wyłącza `cleanup`. Na parkingu czyszczenie wymazało
  szary hełm w 2 z 3 wersji, a w trzeciej wąska maska ucięła go z boków. Po zmianie hełm był na tych samych trzech
  ziarnach. Przy kilku osobach zostają ustawienia z `config/config.toml`.
- Wdrożenie serwera: `modal deploy service/modal_app.py`. Strona: `npx -y wrangler deploy` w katalogu `web/`.
- APK buduje workflow `Android`. Pobrany plik kładziemy przed wdrożeniem strony jako `web/public/bombifikator.apk`
  (jest w `.gitignore`). Każda budowa ma inny podpis, więc przed aktualizacją trzeba odinstalować starą apkę.
