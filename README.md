Zakładadm CUDA Toolkit i CMake ≥ 3.24.

## Kompilacja bez wizualizacji

```
cmake -B build
cmake --build build --config Release --parallel
```
Można bez parallel w razie czego ale z nim szybciej.
To tworzy `build/KMeans` (na Windowsie powinno być`build\Release\KMeans.exe`).

## Kompilacja z wizualizacją

```
cmake -B build-vis -DKMEANS_VIS=ON
cmake --build build-vis --config Release
```

Powstają `build-vis/KMeans` i `build-vis/KMeansVis`. Na Linuksie potrzebne są nagłówki X11 ale na windowsie powinno wystarczyć to co jest w external/.

## Przykładowe uruchomienie

```
./build/KMeans bin gpu1 points_5mln_4d_5c.dat wynik.txt
```

## Uruchomienie wizualizacji

Wymaga danych z d = 3. 

```
./build-vis/KMeansVis bin gpu1 3d_data.dat wynik.txt
```
