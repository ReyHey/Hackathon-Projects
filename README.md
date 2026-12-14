# Mandelbrot Visualizer

En interaktiv Mandelbrot-explorer skrevet i Python. Man kan zoome ind med musen, trække rundt i billedet, skifte farvepalet og gemme det man ser som PNG.

Jeg startede projektet til Hackathon #32 i Aalborg og har siden lavet en hurtigere version.

![Oversigt, Seahorse Valley og et dybt zoom](images/preview_strip.png)

## Kom i gang

```bash
git clone https://github.com/ReyHey/Hackathon-Projects.git
cd Hackathon-Projects/MandelBrotVisualizer
pip install -r requirements.txt
python OptimizedVersion.py
```

`mandelbrot.py` er den første version fra hackathonen. `OptimizedVersion.py` er den jeg har arbejdet videre på, og det er den, man skal køre.

## Styring

| Tast | Funktion |
|---|---|
| Scroll | Zoom ind/ud mod musen |
| Venstreklik + træk | Flyt rundt |
| `[` / `]` | Færre / flere iterationer |
| `A` | Slå adaptive iterationer til/fra |
| `H` | Slå smooth coloring til/fra |
| `C` | Skift farvepalet |
| `E` | Slå histogram-equalization til/fra |
| `1` `2` `3` | Hop til Seahorse Valley, Elephant Valley eller Triple Spiral |
| `S` | Gem billedet som PNG |
| `Q` / `Esc` | Afslut |

## Hvordan det virker

For hver pixel tager man det tilsvarende komplekse tal *c* og itererer

$$z_{n+1} = z_n^2 + c, \quad z_0 = 0$$

Hvis |*z*| aldrig bliver større end 2, hører punktet til mængden og bliver tegnet sort. Ellers farves pixlen efter hvor hurtigt den "slap ud".

Hvis man bare bruger antallet af iterationer som farve, får man tydelige striber. Derfor bruger jeg

$$\mu = n + 1 - \log_2(\log|z_n|)$$

som giver en glidende værdi i stedet for hele tal.

## Fra v1 til den optimerede version

Den første version brugte NumPy og tegnede hele billedet forfra ved hver bevægelse, så det blev hurtigt tungt at zoome. I den nye version har jeg ændret et par ting:

- Selve beregningen er flyttet over i en funktion, der kompileres med Numba (`@njit(parallel=True)`), så den kører som native kode fordelt på alle CPU-kerner. Er Numba ikke installeret, falder den tilbage til NumPy.
- Mens man trækker eller zoomer, tegnes billedet i halv opløsning, og først når man stopper, kommer det i fuld kvalitet. Det gør at programmet føles responsivt.
- Antallet af iterationer stiger automatisk, jo længere man zoomer ind. Ellers forsvinder detaljerne, når man kommer dybt ned.
- Smooth coloring, histogram-equalization og en langsom farveanimation, når man står stille.

| | `mandelbrot.py` | `OptimizedVersion.py` |
|---|---|---|
| Beregning | NumPy | Numba, flere kerner |
| Iterationer | 128 | 512, op til 2000 |
| Under interaktion | Fuld rendering | Preview i lav opløsning |

## Teknologier

Python, NumPy, Numba og Pygame.

## Licens

MIT, se [LICENSE](../LICENSE).
