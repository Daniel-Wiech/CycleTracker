# CycleTracker — Predykcja Cyklu Menstruacyjnego z Hybrydowym On-Device ML

**CycleTracker** to natywna aplikacja mobilna na system **Android** wspomagająca monitorowanie cyklu menstruacyjnego oraz podstawowej temperatury ciała (**BBT** — *Basal Body Temperature*). Projekt łączy lokalną bazę danych **Room**, automatyczną integrację z **Android Health Connect** oraz autorski silnik **uczenia maszynowego działający w 100% na urządzeniu użytkownika (On-Device ML)**, napisany od podstaw w czystym języku **Kotlin** i wspierany przez wstępnie wytrenowane modele globalne (**Transfer Learning / Fine-Tuning**) wyeksportowane z **Pythona (`scikit-learn`)**.

> **Zastrzeżenie medyczne:** Aplikacja ma charakter wyłącznie edukacyjny, badawczy i informacyjny. Prezentowane prognozy oraz wskaźniki fazy cyklu nie stanowią porady medycznej, diagnozy lekarskiej ani metody antykoncepcji.

---

## Spis treści

1. [Ogólny opis projektu i kluczowe funkcje](#1-ogólny-opis-projektu-i-kluczowe-funkcje)
2. [Stos technologiczny](#2-stos-technologiczny)
3. [Struktura plików projektu](#3-struktura-plików-projektu)
4. [Proces pozyskiwania, przygotowania danych oraz predykcji ML](#4-proces-pozyskiwania-przygotowania-danych-oraz-predykcji-ml)
   - [4.1. Architektura przepływu danych (End-to-End Pipeline)](#41-architektura-przepływu-danych-end-to-end-pipeline)
   - [4.2. Pozyskiwanie danych](#42-pozyskiwanie-danych)
   - [4.3. Czyszczenie, filtracja fizjologiczna i inżynieria cech](#43-czyszczenie-filtracja-fizjologiczna-i-inżynieria-cech)
   - [4.4. Trening offline modeli globalnych w Pythonie](#44-trening-offline-modeli-globalnych-w-pythonie)
   - [4.5. Predykcja na urządzeniu, zimny start i Fine-Tuning (Transfer Learning)](#45-predykcja-na-urządzeniu-zimny-start-i-fine-tuning-transfer-learning)
   - [4.6. Kalibracja hiperparametrów (Walk-Forward CV) i ewaluacja modeli](#46-kalibracja-hiperparametrów-walk-forward-cv-i-ewaluacja-modeli)
   - [4.7. Wyznaczanie daty kolejnej miesiączki i detekcja fazy poowulacyjnej BBT](#47-wyznaczanie-daty-kolejnej-miesiączki-i-detekcja-fazy-poowulacyjnej-bbt)
5. [Uruchomienie projektu](#5-uruchomienie-projektu)

---

## 1. Ogólny opis projektu i kluczowe funkcje

Głównym celem projektu jest dokładne prognozowanie długości bieżącego cyklu oraz daty kolejnej miesiączki przy pełnym zachowaniu prywatności użytkowniczki — **żadne dane wrażliwe nie opuszczają telefonu**.

Najważniejsze możliwości systemu:
- **Rejestracja miesiączek i walidacja zakresów:** intuicyjny kalendarz w Jetpack Compose umożliwiający dodawanie, przeglądanie i usuwanie wpisów o krwawieniu z blokadą nakładających się przedziałów dat oraz opcjonalnymi notatkami.
- **Monitorowanie temperatury BBT i synchronizacja z Health Connect:** ręczne wprowadzanie pomiarów temperatury z dokładną datą i godziną oraz automatyczna/ręczna synchronizacja pomiarów (`BasalBodyTemperatureRecord` i `BodyTemperatureRecord`) z ekosystemu **Android Health Connect** (np. ze smartwatchy i opasek).
- **Hybrydowy silnik ML odporny na „zimny start” (Cold Start):** płynne przechodzenie przez trzy etapy adaptacji wraz z napływem danych użytkowniczki:
  1. **Prior populacyjny (Empirical Bayes)** — już od pierwszej zapisanej miesiączki.
  2. **Globalne modele wstępnie wytrenowane (Pre-trained)** — wytrenowane offline na klinicznym zbiorze danych NFP (*FedCycleData*).
  3. **Personalizowany Fine-Tuning na urządzeniu** — dotrenowywanie 3 rodzin modeli (**Regresja Liniowa z regularyzacją L2-SP**, **Las Losowy CART**, **Gradient Boosting**) bezpośrednio na historycznych cyklach użytkowniczki.
- **Równoległa detekcja fazy poowulacyjnej (BBT):** klasyfikator logistyczny wykrywający termiczny skok temperatury po owulacji ($\Delta\text{BBT}$), wspomagający interpretację fazy lutealnej już od pierwszego cyklu.
- **Panel analityczny i wizualizacja jakości ML:** dedykowany ekran predykcji prezentujący prognozowaną datę kolejnej miesiączki, stopień personalizacji modelu, wyniki walidacji krzyżowej i zbioru testowego (`MAE`, `RMSE`, $R^2$) oraz wykresy porównujące wszystkie algorytmy ze średnią kroczącą (Baseline).
- **Nowoczesny interfejs Material 3:** ciemny motyw z dopasowaną paletą różowych akcentów (`Color.kt` / `Theme.kt`), zoptymalizowany pod kątem czytelności kart i wykresów.

---

## 2. Stos technologiczny

| Warstwa | Technologia / Biblioteka | Zastosowanie |
| :--- | :--- | :--- |
| **Język aplikacji mobilnej** | Kotlin `2.0.21` (JVM Target `11`) | Logika aplikacji, UI oraz autorski silnik On-Device ML |
| **Android SDK** | `minSdk = 35`, `targetSdk = 35`, `compileSdk = 36` | Natywne środowisko wykonawcze Android |
| **Interfejs użytkownika** | Jetpack Compose (BOM `2024.09.00`), Material 3 | Deklaratywny interfejs, formularze, karty analityczne i wykresy |
| **Baza danych** | Room `2.8.5` (SQLite + KSP) | Lokalna, reaktywna persystencja danych (`Flow`) z migracjami schematu |
| **Integracja zdrowotna** | Health Connect Client `1.1.0` | Odczyt temperatury podstawowej (BBT) i ogólnej temperatury ciała |
| **On-Device ML & JSON** | Czysty Kotlin (zero zewnętrznych bibliotek ML) | Drzewa CART, Las Losowy, Gradient Boosting, SGD L2-SP, parser JSON, Walk-Forward CV |
| **Trening offline (Pretraining)** | Python `3.11+` (`pandas`, `numpy`, `scikit-learn`) | Czyszczenie zbiorów klinicznych, `GridSearchCV` + `GroupKFold`, eksport do `global_models.json` |
| **Testy automatyczne** | JUnit 4 | Testy jednostkowe fine-tuningu, parsera modeli oraz strojenia hiperparametrów |

---

## 3. Struktura plików projektu

```text
cycletracker/
├── app/
│   ├── build.gradle.kts                          # Konfiguracja modułu Android, zależności Room/Compose/Health Connect
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml               # Uprawnienia Health Connect oraz konfiguracja głównej aktywności
│       │   ├── assets/
│       │   │   └── global_models.json            # Wyeksportowane z Pythona wagi, drzewa CART i priory populacyjne (v2)
│       │   └── java/com/wat/cycletracker/
│       │       ├── MainActivity.kt               # Główny ekran aplikacji (kalendarz, BBT, Health Connect, nawigacja)
│       │       ├── data/                         # WARSTWA DANYCH I INTEGRACJI
│       │       │   ├── CycleDatabase.kt          # Definicja bazy Room (v2) oraz migracja MIGRATION_1_2
│       │       │   ├── DatabaseProvider.kt       # Thread-safe Singleton dostarczający instancję bazy Room
│       │       │   ├── PeriodEntry.kt            # Encja SQLite `period_entries` (miesiączki)
│       │       │   ├── PeriodDao.kt              # Zapytania DAO i strumienie Flow dla miesiączek
│       │       │   ├── TemperatureEntry.kt       # Encja SQLite `temperature_entries` (pomiary temperatury BBT)
│       │       │   ├── TemperatureDao.kt         # Zapytania DAO i strumienie Flow dla temperatur
│       │       │   ├── HealthConnectSyncManager.kt # Paginowany import i deduplikacja temperatur z Health Connect
│       │       │   └── TestDataImporter.kt       # Generator 13 realistycznych cykli demonstracyjnych do testów UI/ML
│       │       ├── ml/                           # WARSTWA UCZENIA MASZYNOWEGO (ON-DEVICE ML)
│       │       │   ├── CycleFeatureExtractor.kt  # Walidacja fizjologiczna, ekstrakcja 8 cech i budowa próbek
│       │       │   ├── CyclePredictionRepository.kt # Orkiestrator potoku ML, trybów adaptacji i predykcji daty
│       │       │   ├── GlobalModelsLoader.kt     # Lekki parser JSON ładujący modele globalne i detektor BBT z assets
│       │       │   ├── ModelTrainer.kt           # Koordynator treningu, fine-tuningu, podziału 80/20 i metryk jakości
│       │       │   ├── HyperparameterTuner.kt    # Strojenie hiperparametrów (Grid Search + Walk-Forward CV)
│       │       │   ├── OnlineLinearRegression.kt # Regresja liniowa SGD z warm-startem i regularyzacją L2-SP
│       │       │   ├── RandomForestPredictor.kt  # Las Losowy (50 drzew CART) + blending Empirical Bayes z modelem globalnym
│       │       │   ├── GradientBoostingPredictor.kt # Gradient Boosting (50 drzew) z dotrenowywaniem na rezyduach (Residual Fine-Tuning)
│       │       │   └── RegressionTree.kt         # Implementacja pojedynczego drzewa regresyjnego CART (minimalizacja SSE)
│       │       └── ui/                           # WARSTWA INTERFEJSU UŻYTKOWNIKA (JETPACK COMPOSE)
│       │           ├── prediction/
│       │           │   └── PredictionScreen.kt   # Ekran analityczny ML (karty prognoz, metryki MAE/RMSE/R², wykresy)
│       │           └── theme/
│       │               ├── Color.kt              # Definicje kolorów i ciemnej palety różowych akcentów
│       │               ├── Theme.kt              # Konfiguracja MaterialTheme (Dark / Light ColorScheme)
│       │               └── Type.kt               # Konfiguracja typografii Material 3
│       └── test/java/com/wat/cycletracker/ml/    # TESTY JEDNOSTKOWE SILNIKA ML
│           ├── GlobalModelsFineTuningTest.kt     # Testy ładowania global_models.json, predykcji i zbieżności fine-tuningu
│           └── HyperparameterTunerTest.kt        # Testy chronologicznej walidacji Walk-Forward CV i redukcji błędu MAE
├── scripts/                                      # POTOK TRENINGU OFFLINE (PYTHON)
│   ├── train_global_models.py                    # Czyszczenie danych klinicznych, trening scikit-learn i eksport JSON
│   └── requirements.txt                          # Zależności Pythona (numpy, pandas, scikit-learn)
├── gradle/libs.versions.toml                     # Katalog wersji bibliotek Gradle
└── build.gradle.kts                              # Główny plik konfiguracyjny projektu Gradle
```

### Szczegółowa rola poszczególnych modułów

#### Warstwa danych (`com.wat.cycletracker.data`)
- **`PeriodEntry.kt` & `PeriodDao.kt`** — reprezentują tabelę `period_entries` przechowującą identyfikator wpisu, datę rozpoczęcia (`startDate` w milisekundach UTC), datę zakończenia (`endDate`) oraz notatki (`notes`). DAO udostępnia reaktywny strumień `Flow<List<PeriodEntry>>` sortowany malejąco po dacie rozpoczęcia.
- **`TemperatureEntry.kt` & `TemperatureDao.kt`** — reprezentują tabelę `temperature_entries` z dokładnym znacznikiem czasu pomiaru (`measuredAt`), wartością w stopniach Celsjusza (`temperatureCelsius`) oraz źródłem pochodzenia (`"MANUAL"`, `"HEALTH_CONNECT"` lub `"TEST"`).
- **`CycleDatabase.kt` & `DatabaseProvider.kt`** — konfigurują bazę SQLite `cycle_tracker_database` w wersji `2` wraz z bezstratną migracją `MIGRATION_1_2` (dodającą tabelę pomiarów temperatury).
- **`HealthConnectSyncManager.kt`** — odpowiada za weryfikację dostępności usług Health Connect, obsługę uprawnień (`READ_BASAL_BODY_TEMPERATURE`, `READ_BODY_TEMPERATURE`) oraz stronicowane (`pageToken`) pobieranie pomiarów z ostatnich 30 dni z automatyczną deduplikacją po znaczniku czasu `measuredAt`.
- **`TestDataImporter.kt`** — narzędzie pozwalające jednym kliknięciem załadować zestaw 13 realistycznych okresów (obejmujących 12 pełnych cykli), co umożliwia natychmiastowe przetestowanie pełnego trybu `FINE_TUNED` i walidacji holdout bez nadpisywania ręcznych wpisów użytkowniczki.

#### Warstwa uczenia maszynowego (`com.wat.cycletracker.ml`)
- **`CycleFeatureExtractor.kt`** — przekształca surowe encje z bazy Room w zwalidowane obiekty domenowe oraz 8-elementowe wektory cech `DoubleArray(8)`, dbając o pełną zgodność skalowania pomiędzy Pythonem a Kotlinem.
- **`GlobalModelsLoader.kt`** — zawiera własny, bezbiblioteczny parser `SimpleJsonParser`, który wczytuje plik `assets/global_models.json` do struktur w pamięci (`GlobalModelsBundle`), odtwarzając priory populacyjne, wagi regresji liniowej, gotowe lasy/komitety drzew `RegressionTree` oraz klasyfikator `GlobalBbtOvulationDetector`.
- **`OnlineLinearRegression.kt`, `RandomForestPredictor.kt`, `GradientBoostingPredictor.kt`, `RegressionTree.kt`** — autorskie implementacje trzech algorytmów regresyjnych obsługujące zarówno predykcję z zamrożonego modelu globalnego, jak i lokalne dotrenowanie (Fine-Tuning) na małych próbkach danych.
- **`HyperparameterTuner.kt`** — przeszukuje siatkę 72 kombinacji hiperparametrów przy użyciu chronologicznej walidacji rozszerzającego się okna (*Walk-Forward / Expanding-Window Cross-Validation*).
- **`ModelTrainer.kt`** — zarządza przygotowaniem reprezentatywnych próbek (1 próbka na ukończony cykl), podziałem chronologicznym 80% train / 20% test, wyliczeniem wagi personalizacji $\alpha$, obliczeniem metryk (`MAE`, `RMSE`, $R^2$, `Baseline MAE`), wyborem najlepszego modelu i przetrenowaniem modeli produkcyjnych na 100% historii użytkowniczki.
- **`CyclePredictionRepository.kt`** — spina cały potok ML wykonywany asynchronicznie na puli wątków obliczeniowych `Dispatchers.Default`, zwracając do UI kompletny obiekt `PredictionComparisonResult`.

#### Warstwa UI (`com.wat.cycletracker` & `com.wat.cycletracker.ui`)
- **`MainActivity.kt`** — zarządza stanem głównym, reaktywnym przeliczaniem predykcji (`LaunchedEffect(periods, temperatures)`), formularzami wprowadzania danych oraz przełączaniem do ekranu szczegółowej analityki.
- **`PredictionScreen.kt`** — wizualizuje działanie silnika ML: wyróżnia zwycięski model, pokazuje poziom personalizacji i tryb adaptacji, status fazy poowulacyjnej BBT, tabelę metryk oraz wykresy porównawcze.
- **`Color.kt`, `Theme.kt`, `Type.kt`** — definiują spójny system stylistyczny Material 3 z dedykowanym ciemnym motywem opartym na odcieniach eleganckiego różu (`DarkPrimaryPink`, `DarkSurfaceCard`, `DarkBackground`).

---

## 4. Proces pozyskiwania, przygotowania danych oraz predykcji ML

### 4.1. Architektura przepływu danych (End-to-End Pipeline)

```mermaid
flowchart TD
    subgraph OFFLINE["1. Etap Offline (Python / scikit-learn)"]
        A1["Zbiór kliniczny FedCycleData (125 kobiet, 1203 próbki)"] --> B1["Czyszczenie i filtracja (cykle 15-60 dni, brak luk)"]
        A2["Zbiór temperatur BBT (39 osób, 1593 dni)"] --> B2["Okno poranne 05:00-08:00 i cechy delta BBT"]
        B1 --> C1["GroupShuffleSplit 80/20 + GridSearchCV (GroupKFold 5)"]
        B2 --> C2["Trening klasyfikatora fazy poowulacyjnej BBT"]
        C1 --> D1["Eksport wag, 50-drzewowych struktur CART i priorów"]
        C2 --> D1
        D1 --> E1["app/src/main/assets/global_models.json"]
    end

    subgraph ACQ["2. Pozyskiwanie danych na urządzeniu (Android)"]
        U1["Kalendarz miesiączek (UI)"] --> DB["Baza SQLite / Room"]
        U2["Ręczny formularz BBT (UI)"] --> DB
        U3["Android Health Connect (synchronizacja 30 dni)"] --> DB
    end

    subgraph ONDEVICE["3. Przygotowanie danych i predykcja On-Device (Kotlin)"]
        DB --> FE["CycleFeatureExtractor: filtracja (15-60 dni, 34-40°C) i wektor 8 cech"]
        E1 --> GL["GlobalModelsLoader: odczyt modeli globalnych i priorów"]
        FE --> ADAPT{"Liczba danych użytkowniczki"}
        GL --> ADAPT
        ADAPT -->|"1-3 okresy (brak 3 cykli historii)"| M1["POPULATION_PRIOR: Empirical Bayes Shrinkage"]
        ADAPT -->|"4-5 okresów (0-1 próbek treningowych)"| M2["GLOBAL_PRETRAINED: zamrożone modele globalne"]
        ADAPT -->|"min. 6 okresów (min. 2 próbki treningowe)"| M3["FINE_TUNED: L2-SP / Empirical Bayes / Residual Boosting"]
        M3 --> CV["Walk-Forward CV (od 5 próbek) + Holdout 80/20 (od 8 próbek)"]
        M1 --> OUT["Prognoza długości cyklu (15-60 dni) i daty kolejnej miesiączki"]
        M2 --> OUT
        CV --> OUT
        FE --> BBT["GlobalBbtOvulationDetector: prawdopodobieństwo fazy poowulacyjnej"]
        GL --> BBT
        BBT --> OUT
    end
```

---

### 4.2. Pozyskiwanie danych

System czerpie dane z trzech komplementarnych źródeł na urządzeniu oraz dwóch klinicznych zbiorów referencyjnych w fazie pretrainingu:

1. **Ręczne wprowadzanie danych w aplikacji (`MainActivity.kt`):**
   - **Miesiączki:** użytkowniczka wybiera datę rozpoczęcia i zakończenia krwawienia. Warstwa UI weryfikuje poprawność przedziału (`endDate >= startDate`) oraz blokuje zapis okresów nakładających się na już istniejące wpisy w bazie.
   - **Pomiary temperatury BBT:** użytkowniczka podaje temperaturę w `°C` (wstępna walidacja wejścia `30.0..45.0 °C`), datę oraz dokładną godzinę pomiaru. Rekord trafia do tabeli `temperature_entries` z oznaczeniem `source = "MANUAL"`.
2. **Synchronizacja z Android Health Connect (`HealthConnectSyncManager.kt`):**
   - Podczas uruchomienia aplikacji (jeśli przyznano uprawnienia) lub na żądanie użytkowniczki wykonywany jest paginowany odczyt z ostatnich `30` dni.
   - W pierwszej kolejności pobierane są rekordy `BasalBodyTemperatureRecord` (wyższy priorytet kliniczny), a następnie `BodyTemperatureRecord`.
   - Odrzucane są odczyty spoza przedziału `30.0..45.0 °C`. Przed zapisem do bazy Room menedżer sprawdza zbiór istniejących znaczników `measuredAt`, co gwarantuje **pełną idempotentność i brak duplikatów** przy wielokrotnej synchronizacji (`source = "HEALTH_CONNECT"`).
3. **Zbiory danych klinicznych w treningu offline (`scripts/train_global_models.py`):**
   - **`FedCycleData071012 (2).csv`** — kliniczny zbiór obserwacji cyklu (Natural Family Planning), z którego po rygorystycznej filtracji ciągłości cykli powstają **1203 próbki od 125 kobiet** oraz statystyki populacyjne (średnia długość cyklu, fazy lutealnej i krwawienia).
   - **`temperature_ovulation_dataset.csv`** — zbiór ciągłych pomiarów temperatury z oznaczonym statusem owulacji, z którego ekstrahowane są poranne odczyty BBT (**1593 dni pomiarowych od 39 osób**).

---

### 4.3. Czyszczenie, filtracja fizjologiczna i inżynieria cech

Za transformację surowych rekordów SQLite do postaci numerycznej odpowiada klasa `CycleFeatureExtractor.kt` (oraz analogiczna logika w `train_global_models.py`). Proces przebiega w czterech krokach:

#### Krok 1: Walidacja i filtracja długości cykli
- Daty rozpoczęcia miesiączek (`startDate`) są przeliczane na lokalne daty kalendarzowe (`LocalDate`), deduplikowane i sortowane rosnąco.
- Długość $i$-tego cyklu wyznaczana jest jako liczba dni pomiędzy kolejnymi początkami krwawienia:
  $$L_i = \text{daysBetween}(\text{start}_i, \text{start}_{i+1})$$
- **Filtr fizjologiczny (`15..60` dni):** do dalszego modelowania dopuszczane są wyłącznie cykle spełniające warunek $15 \le L_i \le 60$. Odfiltrowuje to błędy wynikające z kilkumiesięcznego zaprzestania logowania danych w aplikacji, ciąży lub śródcyklicznych plamień omyłkowo zapisanych jako osobna miesiączka. W skrypcie Python dodatkowo wymagana jest ścisła ciągłość numeracji cykli (`CycleNumber[i] - CycleNumber[i-1] == 1`), aby okno `[t-3, t-2, t-1]` nie przeskakiwało nad brakującymi miesiącami.

#### Krok 2: Dzienny wybór porannej temperatury BBT i okna czasowe
- Do ekstrakcji cech ML dopuszczane są wyłącznie skończone pomiary z wąskiego zakresu fizjologicznego **`34.0..40.0 °C`** (odrzucającego błędy sensora oraz wysoką gorączkę infekcyjną).
- Jeżeli jednego dnia zapisano więcej niż jeden pomiar (np. poranny BBT oraz wieczorny odczyt ze smartwatcha), ekstraktor wybiera **najwcześniejszy pomiar z danego dnia** (`minByOrNull { it.measuredAt }` w Kotlinie; w zbiorze ciągłym w Pythonie najwcześniejszy pomiar z okna porannego `05:00–08:00`). Odpowiada to definicji podstawowej temperatury ciała mierzonej tuż po przebudzeniu.
- Dla wybranego dnia predykcji `predictionDate` w bieżącym cyklu rozpoczynającym się w `cycleStart` obliczane są dwie średnie kroczące (każda wymaga **co najmniej 2 ważnych dni pomiarowych** w oknie — w przeciwnym razie przyjmuje wartość `null`, chroniąc model przed szumem pojedynczego odczytu):
  - **`baseline`** (temperatura bazowa fazy folikularnej): średnia BBT z pierwszych 7 dni cyklu, tj. z przedziału $[\text{cycleStart}, \min(\text{cycleStart} + 6, \text{predictionDate})]$.
  - **`recent`** (temperatura bieżąca): średnia BBT z ostatnich 3 dni, tj. z przedziału $[\max(\text{cycleStart}, \text{predictionDate} - 2), \text{predictionDate}]$.

#### Krok 3: Budowa 8-elementowego wektora cech (`FEATURE_COUNT = 8`)
Każda obserwacja przekazywana do dowolnego modelu (zarówno w Pythonie, jak i w Kotlinie) ma identyczną postać wektora $\mathbf{x} \in \mathbb{R}^8$:

| Indeks | Nazwa cechy | Wzór / Definicja | Znaczenie domenowe |
| :---: | :--- | :--- | :--- |
| `x[0]` | `cycle_t_minus_3` | $L_{t-3} / 30.0$ | Znormalizowana długość cyklu sprzed 3 okresów |
| `x[1]` | `cycle_t_minus_2` | $L_{t-2} / 30.0$ | Znormalizowana długość cyklu sprzed 2 okresów |
| `x[2]` | `cycle_t_minus_1` | $L_{t-1} / 30.0$ | Znormalizowana długość ostatniego ukończonego cyklu |
| `x[3]` | `prediction_day` | $\text{clamp}(\text{day}, 1, 60) / 30.0$ | Dzień bieżącego cyklu, w którym wykonywana jest predykcja |
| `x[4]` | `recent_centered` | $\text{recent} - 36.5$ *(lub `0.0` przy braku)* | Odchylenie bieżącej temperatury BBT od poziomu referencyjnego $36.5\,^\circ\text{C}$ |
| `x[5]` | `delta_bbt` | $\text{recent} - \text{baseline}$ *(lub `0.0` przy braku)* | Termiczny skok temperatury ($\Delta\text{BBT}$) względem początku cyklu |
| `x[6]` | `has_recent` | `1.0` jeśli `recent != null`, inaczej `0.0` | Flaga obecności bieżących pomiarów BBT (maska braków danych) |
| `x[7]` | `has_baseline` | `1.0` jeśli `baseline != null`, inaczej `0.0` | Flaga obecności bazowych pomiarów BBT z dni 1–7 cyklu |

> **Dlaczego brakujące temperatury są kodowane przez `0.0` + flagi binarne `x[6]`, `x[7]`?**  
> Dzięki wycentrowaniu temperatury wokół $36.5\,^\circ\text{C}$ oraz użyciu jawnych flag dostępności, brak pomiarów z opaski/termometru nie zaburza iloczynu skalarnego w regresji liniowej, a drzewa decyzyjne CART mogą tworzyć podziały warunkowe zależne od tego, czy użytkowniczka mierzy temperaturę.

#### Krok 4: Budowa lokalnych próbek treningowych na urządzeniu
- Aby utworzyć pierwszą pełną próbkę treningową $( \mathbf{x}, y )$ na telefonie, potrzebnych jest minimum **5 zapisanych miesiączek** (co daje **4 ukończone cykle**: 3 pierwsze tworzą historię $[L_{t-3}, L_{t-2}, L_{t-1}]$, a czwarty stanowi wartość docelową $y = L_t$).
- `CycleFeatureExtractor` generuje punkty kontrolne w dniach `TRAINING_DAYS = [7, 14, 21, 28, 35]` (dla dni mniejszych od rzeczywistej długości danego cyklu), a następnie `ModelTrainer.prepareCycleSamples()` wybiera **dokładnie jedną reprezentatywną próbkę na każdy ukończony cykl** (preferując dzień 14., tj. okolice owulacji, przy warunku `predictionDay <= 14`). Zapobiega to sztucznemu zawyżaniu wagi dłuższych cykli (które miałyby więcej punktów kontrolnych niż cykle krótsze) oraz gwarantuje brak przecieku informacji między zbiorami treningowym i walidacyjnym.

---

### 4.4. Trening offline modeli globalnych w Pythonie

Skrypt `scripts/train_global_models.py` przygotowuje bazę wiedzy populacyjnej zapisywaną w pliku `app/src/main/assets/global_models.json` (`schema_version = 2`):

1. **Podział grupowy bez wycieku danych (`GroupShuffleSplit` + `GroupKFold`):**
   - Jedna kobieta posiada w zbiorze wiele kolejnych cykli. Zwykły losowy podział wierszy spowodowałby wyciek danych (*data leakage*), ponieważ te same cykle mogłyby wystąpić jako cel w zbiorze treningowym i jako cechy opóźnione w zbiorze testowym.
   - Skrypt dzieli dane **po identyfikatorach osób (`ClientID` / `person_id`)**: **80% kobiet** trafia do zbioru treningowego, a **20% kobiet** stanowi całkowicie niezależny zbiór testowy. Dobór hiperparametrów odbywa się przez `GridSearchCV` z 5-krotną walidacją grupową `GroupKFold(n_splits=5)`.
2. **Trening 3 globalnych modeli długości cyklu (*FedCycleData*, 1203 próbki, 125 kobiet):**
   - Porównywane są modele `Ridge`, `RandomForestRegressor` (50 drzew) oraz `GradientBoostingRegressor` (50 drzew) względem punktu odniesienia (średnia z 3 poprzednich cykli: `Test MAE = 1.906` dni).
   - Wszystkie 3 modele pobijają baseline na niezależnym zbiorze testowym, a najlepszy wynik osiąga **`linear_ridge` (`Test MAE = 1.851` dni, `RMSE = 2.527` dni, $R^2 = 0.328$)** z wagami dla trzech poprzednich cykli `[8.263, 8.392, 5.870]` i wyrazem wolnym `bias = 7.252`.
   - Wyznaczane są również priory populacyjne: średnia długość cyklu `29.85` dni (mediana `29.0` dni), średnia długość fazy lutealnej `13.14 ± 2.05` dni oraz średni czas krwawienia `5.23` dni.
3. **Trening detektora fazy poowulacyjnej BBT (*temperature_ovulation_dataset*, 1593 próbki, 39 osób):**
   - Na parze cech `[recent - 36.5, recent - baseline]` trenowana jest ważona regresja logistyczna (`LogisticRegression(class_weight="balanced")`) porównywana z `RandomForestClassifier` (`AUC = 0.695`) oraz prostą regułą progową $\Delta\text{BBT} \ge 0.2\,^\circ\text{C}$.
   - Wyeksportowany detektor logistyczny (`weights = [1.937, 3.061]`, `bias = -0.0735`, próg decyzyjny `threshold = 0.40`) osiąga wysoką czułość wykrywania fazy poowulacyjnej (`Recall = 0.781`).
4. **Serializacja struktur drzewiastych do JSON:**
   - Każde drzewo z modeli `scikit-learn` (`tree_`) jest rekurencyjnie konwertowane do płaskiej listy węzłów `{feature, threshold, left, right, value}`, którą `GlobalModelsLoader.kt` bezstratnie odtwarza jako natywne obiekty `RegressionTree` w Kotlinie.

---

### 4.5. Predykcja na urządzeniu, zimny start i Fine-Tuning (Transfer Learning)

Po każdej zmianie w bazie Room `CyclePredictionRepository` uruchamia potok predykcyjny i automatycznie dobiera jeden z trybów adaptacji (`ModelAdaptationMode`) w zależności od liczby zgromadzonych danych:

| Tryb adaptacji | Liczba zapisanych miesiączek | Liczba lokalnych próbek treningowych ($n$) | Działanie silnika ML |
| :--- | :---: | :---: | :--- |
| **`POPULATION_PRIOR`** | `1 – 3` *(0–2 ukończone cykle)* | `0` *(brak pełnego wektora 3 cykli)* | Estymator **Empirical Bayes** łączący średnią populacyjną $\mu_0 = 29.85$ dni z dotychczasowymi cyklami użytkowniczki. |
| **`GLOBAL_PRETRAINED`** | `4 – 5` *(3–4 ukończone cykle)* | `0 – 1` *(jest już wektor 8 cech)* | Predykcja bezpośrednio z zamrożonych modeli globalnych (`global_models.json`), waga personalizacji $\alpha = 0\%$. |
| **`FINE_TUNED`** | `>= 6` *(min. 5 ukończonych cykli)* | `n >= 2` | Pełny **Transfer Learning / Fine-Tuning** wszystkich 3 modeli na danych użytkowniczki z rosnącą wagą personalizacji $\alpha$. |
| *(Fallback `LOCAL_ONLY`)* | `>= 6` *(gdy brak pliku JSON)* | `n >= 2` | Trening modeli wyłącznie od zera na danych lokalnych. |

#### Etap 1: Zimny start (`POPULATION_PRIOR`, 1–3 miesiączki)
Gdy użytkowniczka nie ma jeszcze 3 ukończonych cykli wymaganych do zbudowania wektora cech, długość cyklu szacowana jest ze wzoru kurczenia bayesowskiego (*Empirical Bayes Shrinkage*) ze stałą siły prioru $k = 3.0$:

$$\hat{L} = \frac{3.0 \cdot \mu_0 + \sum_{i=1}^{m} L_i}{3.0 + m}, \quad m \in \{0, 1, 2\}$$

Dla pierwszej miesiączki ($m = 0$) aplikacja prognozuje średnią populacyjną ($\approx 30$ dni), a z każdym kolejnym cyklem płynnie przesuwa prognozę w stronę indywidualnego rytmu użytkowniczki, chroniąc ją przed nadmierną reakcją na pojedynczy nietypowy miesiąc.

#### Etap 2: Modele globalne (`GLOBAL_PRETRAINED`, 4–5 miesiączek)
Po zarejestrowaniu 3 ukończonych cykli bieżący cykl posiada już kompletny 8-elementowy wektor cech $\mathbf{x}$. Ponieważ liczba lokalnych próbek treningowych ($n \le 1$) jest jeszcze zbyt mała na bezpieczne dotrenowanie bez przeuczenia, predykcję generują bezpośrednio wszystkie 3 modele globalne wczytane z `global_models.json` (domyślnie wybierany jest zwycięzca walidacji offline — `Regresja Liniowa`).

#### Etap 3: Personalizowany Fine-Tuning (`FINE_TUNED`, $\ge 6$ miesiączek, $n \ge 2$ próbek)
Wraz z przybywaniem kolejnych cykli rośnie współczynnik zaufania do danych lokalnych (*Empirical Bayes Personalization Weight*) ze stałą `PRIOR_STRENGTH = 6.0`:

$$\alpha(n) = \frac{n}{n + 6.0}$$

Przykładowo: dla $n = 2$ próbek personalizacja wynosi $25\%$, dla $n = 6$ próbek osiąga $50\%$, a dla $n = 18$ próbek przekracza $75\%$. Każda z trzech architektur realizuje Transfer Learning w sposób dopasowany do swojej matematycznej struktury:

1. **`OnlineLinearRegression.kt` — Warm-Start SGD z regularyzacją L2-SP:**
   - Wagi $\mathbf{w}$ oraz `bias` są inicjalizowane wagami globalnego modelu `Ridge` ($\mathbf{w}_{\text{prior}}, b_{\text{prior}}$).
   - Podczas kolejnych epok stochastycznego spadku wzdłuż gradientu (SGD) z przycinaniem błędu (`error.coerceIn(-10.0, 10.0)`) stosowana jest regularyzacja **L2-SP** (*L2 Starting Point*), która karze model za oddalanie się od **wiedzy populacyjnej**, a nie od zera:
     $$w_j \leftarrow w_j - \eta \left( (\hat{y} - y)\, x_j + \lambda (w_j - w_{j,\text{prior}}) \right)$$
   - Zapobiega to zjawisku *catastrophic forgetting* (katastrofalnego zapominania wiedzy globalnej) przy małej liczbie lokalnych cykli.

2. **`RandomForestPredictor.kt` — Komitet 50 drzew CART + Empirical Bayes Blending:**
   - Na lokalnych próbkach użytkowniczki trenowany jest osobny las 50 drzew regresyjnych CART (`RegressionTree.kt`) z losowaniem bootstrapowym ze zwracaniem oraz losowym podzbiorem $\lfloor\sqrt{8}\rfloor = 2$ cech w każdym węźle (kryterium minimalizacji sumy kwadratów błędów `SSE`).
   - Końcowa predykcja stanowi ważoną kombinację zamrożonego lasu globalnego oraz lasu lokalnego:
     $$\hat{y}_{\text{RF}}(\mathbf{x}) = (1 - \alpha)\, \hat{y}_{\text{RF,global}}(\mathbf{x}) + \alpha\, \hat{y}_{\text{RF,local}}(\mathbf{x})$$

3. **`GradientBoostingPredictor.kt` — Residual Fine-Tuning (Boosting na rezyduach modelu globalnego):**
   - Zamiast zaczynać od średniej arytmetycznej, model przyjmuje jako predykcję bazową odpowiedź globalnego komitetu Gradient Boostingu: $F_0(\mathbf{x}) = \hat{y}_{\text{GB,global}}(\mathbf{x})$.
   - Kolejne płytkie drzewa lokalne $h_m(\mathbf{x})$ ($m = 1, \dots, 50$) uczą się wyłącznie **indywidualnych błędów rezydualnych** (odchyleń konkretnej kobiety od wzorca populacyjnego) $r_i = y_i - F_{m-1}(\mathbf{x}_i)$:
     $$\hat{y}_{\text{GB}}(\mathbf{x}) = \hat{y}_{\text{GB,global}}(\mathbf{x}) + \alpha \sum_{m=1}^{M} \nu\, h_m(\mathbf{x})$$

---

### 4.6. Kalibracja hiperparametrów (Walk-Forward CV) i ewaluacja modeli

Aby modele dynamicznie dostosowywały swoją złożoność do regularności cyklu konkretnej użytkowniczki, na urządzeniu działa moduł `HyperparameterTuner.kt`:

- **Chronologiczna walidacja rozszerzającego się okna (*Walk-Forward CV*, dla $n \ge 5$ próbek):**
  - W szeregach czasowych nie wolno tasować danych losowo. Tuner tworzy do `MAX_CV_FOLDS = 5` chronologicznych podziałów (przy minimalnym oknie początkowym `MIN_INITIAL_TRAIN_SIZE = 3`):
    - Krok 1: trening na cyklach `[0..2]` $\rightarrow$ walidacja na cyklu `[3]`
    - Krok 2: trening na cyklach `[0..3]` $\rightarrow$ walidacja na cyklu `[4]`
    - $\dots$ itd. aż do ostatniego cyklu treningowego.
  - Przeszukiwane są **72 kombinacje hiperparametrów**:
    - *Regresja Liniowa (27 kombinacji):* `learningRate` $\in \{0.005, 0.015, 0.03\}$, `epochs` $\in \{25, 60, 100\}$, `l2Regularization` $\in \{0.005, 0.02, 0.08\}$.
    - *Las Losowy (18 kombinacji):* `nTrees` $\in \{30, 50\}$, `maxDepth` $\in \{3, 4, 6\}$, `minSamplesLeaf` $\in \{1, 2, 3\}$.
    - *Gradient Boosting (27 kombinacji):* `nEstimators` $\in \{20, 40, 60\}$, `learningRate` $\in \{0.03, 0.06, 0.1\}$, `maxDepth` $\in \{2, 3, 4\}$.
- **Chronologiczny zbiór testowy Holdout 80/20 (dla $n \ge 8$ próbek, tj. $\ge 12$ miesiączek):**
  - Najstarsze **80% próbek** tworzy zbiór `train` (na którym wykonywany jest Walk-Forward CV, dobór hiperparametrów oraz **wybór zwycięskiego modelu na podstawie najniższego `CV MAE`**).
  - Najnowsze **20% próbek** stanowi nietknięty zbiór `test`, na którym wyliczane są obiektywne metryki prezentowane w UI:
    - **MAE** (*Mean Absolute Error* — średni błąd bezwzględny w dniach),
    - **RMSE** (*Root Mean Squared Error* — pierwiastek błędu średniokwadratowego),
    - **$R^2$** (*Współczynnik determinacji*),
    - **Baseline MAE** — błąd klasycznej średniej ruchomej z 3 ostatnich cykli na tym samym zbiorze testowym.
- **Finalny trening produkcyjny:** po zakończeniu oceny statystycznej wybrane hiperparametry są wykorzystywane do ostatecznego dotrenowania wszystkich trzech modeli na **100% dostępnych próbek użytkowniczki**, dzięki czemu prognoza bieżącego cyklu uwzględnia również najnowsze miesiące.

---

### 4.7. Wyznaczanie daty kolejnej miesiączki i detekcja fazy poowulacyjnej BBT

1. **Wyznaczenie daty kolejnej miesiączki:**
   - Surowa prognoza długości cyklu $\hat{y}$ ze zwycięskiego modelu jest zabezpieczana przed wartościami niefizjologicznymi przez obcięcie do przedziału `[15.0, 60.0]` dni oraz zaokrąglenie do pełnych dni:
     $$\text{nextPeriodDate} = \text{latestPeriodStart} + \text{round}\big(\text{clamp}(\hat{y}, 15.0, 60.0)\big)\text{ dni}$$
2. **Równoległa ocena fazy poowulacyjnej BBT (`GlobalBbtOvulationDetector`):**
   - Niezależnie od liczby historycznych cykli (nawet w pierwszym miesiącu używania aplikacji!), jeśli w bieżącym cyklu zgromadzono ważne średnie `recent` oraz `baseline`, klasyfikator logistyczny oblicza prawdopodobieństwo znajdowania się w fazie poowulacyjnej (lutealnej):
     $$P(\text{po owulacji}) = \sigma\big(1.937 \cdot (\text{recent} - 36.5) + 3.061 \cdot (\text{recent} - \text{baseline}) - 0.0735\big)$$
   - Przekroczenie progu `0.40` sygnalizuje na ekranie analitycznym wykrycie skoku temperatury BBT potwierdzającego wejście w fazę lutealną.

---

## 5. Uruchomienie projektu

### Aplikacja mobilna Android
1. Otwórz główny katalog projektu `cycletracker` w **Android Studio** (Ladybug lub nowszym) z obsługą **JDK 11+** oraz **Android SDK 35/36**.
2. Zsynchronizuj projekt z plikami Gradle (`Sync Project with Gradle Files`). Plik `app/src/main/assets/global_models.json` znajduje się już w repozytorium, więc aplikacja jest od razu gotowa do działania.
3. Aby zbudować aplikację lub uruchomić testy jednostkowe silnika ML z terminala:
   ```powershell
   .\gradlew.bat :app:assembleDebug
   .\gradlew.bat :app:testDebugUnitTest
   ```

### Ponowny trening modeli globalnych (opcjonalnie, Python)
Jeżeli chcesz samodzielnie przetrenować modele globalne i wygenerować nowy plik `global_models.json`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r scripts\requirements.txt

python scripts\train_global_models.py `
  --fed-cycle-csv "sciezka\do\FedCycleData071012 (2).csv" `
  --temp-csv "sciezka\do\temperature_ovulation_dataset.csv" `
  --output app\src\main\assets\global_models.json
```
