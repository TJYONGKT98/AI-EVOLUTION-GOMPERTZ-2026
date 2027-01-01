Capstone project for The Evolution of Machine Learning and AI (SETU).

The project asks whether a model that learns only from the Gompertz growth law, with no measured data, can predict the year a Sitka spruce stand reaches 90% of its maximum height, within ±0.5 years of the exact formula. This repository holds the notebooks behind each section of the report.

## Step 1: the law and its answer sheet

**Notebook:** `capstone_step1.ipynb`

The notebook:

1. Sets the three constants for Sitka spruce (report Table 1). The planting height comes from a published range. The maximum height and growth rate are fitted to three published yield class 24 heights.
2. Writes the Gompertz law as code: `return a * y * np.log(b / y)`, with `a` = r and `b` = K.
3. Makes the answer sheet two ways: with the exact formula, and with a numerical solver (`scipy.integrate.solve_ivp`).
4. Measures how closely the two agree.
5. Finds the year of 90% of maximum height, which is the target for the success test.
6. Draws Figure 1 and saves it as `figure1_answer_sheet.png`.

### Expected results

| Result | Value |
| --- | --- |
| Maximum height K | 30.3 m |
| Growth rate r | 0.103 per year |
| Height at planting h0 | 0.3 m |
| Largest gap between exact formula and solver (0–40 years) | about 5.7 × 10⁻⁹ m |
| Year of 90% of maximum height | 36.68 years |
| Success-test window for the model (Step 2) | 36.18 to 37.18 years |

The random seed is fixed at 42. Step 1 itself has no randomness, so it gives the same results on every run.

## Step 2: the model that learns only from the law

**Notebook:** `capstone_step2.ipynb`

The notebook trains a small neural network (a physics-informed neural network) that never sees a measured or example height. At each step it checks how well its curve obeys the Gompertz law at 200 checking points between 0 and 40 years, and adjusts its weights to reduce the mismatch.

- **Network:** 1 → 32 → 32 → 1, tanh, 1,153 parameters.
- **Start built in:** h = K × exp( ln(h0 ÷ K) + τ × N(τ) ), so h(0) = 0.3 m exactly.
- **Training:** Adam, learning rate 0.001 halved every 5,000 steps, 20,000 steps; about 25 seconds on a CPU.
- **Outputs:** Figure 2 (`figure2_loss_curve.png`), Figure 3 (`figure3_model_vs_answer_sheet.png`) and the trained model (`law_only_model.pt`).

### Expected results

| Result | Value |
| --- | --- |
| Largest height error over 0–40 years | about 0.009 m |
| Year of 90% of maximum height, model | 36.66 years |
| Year of 90% of maximum height, exact | 36.68 years |
| Success test (within ±0.5 years) | PASS (difference 0.02 years) |
| Size | 1,153 parameters |
| Time per answer | about 0.1 ms |

The random seed is fixed at 42. Results on other hardware or PyTorch versions may differ in the last decimal place, but the test should still pass.

## How to run

### In Google Colab (recommended)

1. Go to [colab.research.google.com](https://colab.research.google.com) and choose **File → Upload notebook**, or open the notebook straight from this repository with **File → Open notebook → GitHub**.
2. Choose **Runtime → Run all**.
3. Figure 1 appears in the notebook. The saved copy, `figure1_answer_sheet.png`, is in the **Files** panel on the left.

Colab already has every package the notebook needs, so nothing needs installing.

### On your own computer

```bash
pip install -r requirements.txt
jupyter notebook capstone_step1.ipynb
```

Then run all cells in order, Step 1 before Step 2.

## Files

| File | What it is |
| --- | --- |
| `capstone_step1.ipynb` | Step 1: the law, the answer sheet and the 90% year |
| `figure1_answer_sheet.png` | Figure 1 for report Section 3 |
| `capstone_step2.ipynb` | Step 2: the law-only model, its loss curve and the success test |
| `figure2_loss_curve.png` | Figure 2 for report Section 4 |
| `figure3_model_vs_answer_sheet.png` | Figure 3 for report Section 4 |
| `law_only_model.pt` | The trained Step 2 model, used again in Steps 3 and 4 |
| `requirements.txt` | Python packages needed |
| `README.md` | This file |

## Sources for the constants

- Planting height: the 20–40 cm plant height range in an Irish study of mechanised and manual Sitka spruce planting ([core.ac.uk](https://core.ac.uk/download/268177144.pdf)).
- 12 m at 15 years for yield class 24–30: Teagasc, *Part one: Thinning of high-yielding Sitka spruce – an overview and results* ([teagasc.ie](https://teagasc.ie/news--events/daily/part-one-thinning-of-high-yielding-sitka-spruce---an-overview-and-results/)).
- 25 m at 34 years and 30 m at 45 years for yield class 24: Irish Farmers Journal, *The advantages of letting your forest mature* ([farmersjournal.ie](https://www.farmersjournal.ie/more/forestry/the-advantages-of-letting-your-forest-mature-295352)).

## AI use

AI tools were used in this project, and each use is recorded in the AI-use log (report Appendix B). For Steps 1 and 2, Claude drafted the notebooks and this README. The author ran the notebook in Colab and checked the results against the exact formula.
