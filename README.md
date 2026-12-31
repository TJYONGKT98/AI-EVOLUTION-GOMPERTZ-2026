Capstone project for The Evolution of Machine Learning and AI (SETU).

The project asks whether a model that learns only from the Gompertz growth law, with no measured data, can predict the year a Sitka spruce stand reaches 90% of its maximum height, within ±0.5 years of the exact formula. This repository holds the notebooks behind each section of the report.

Step 1: the law and its answer sheet

Notebook: capstone_step1.ipynb

The notebook:

Sets the three constants for Sitka spruce (report Table 1). The planting height comes from a published range. The maximum height and growth rate are fitted to three published yield class 24 heights.
Writes the Gompertz law as code: return a * y * np.log(b / y), with a = r and b = K.
Makes the answer sheet two ways: with the exact formula, and with a numerical solver (scipy.integrate.solve_ivp).
Measures how closely the two agree.
Finds the year of 90% of maximum height, which is the target for the success test.
Draws Figure 1 and saves it as figure1_answer_sheet.png.
Expected results
Result	Value
Maximum height K	30.3 m
Growth rate r	0.103 per year
Height at planting h0	0.3 m
Largest gap between exact formula and solver (0–40 years)	about 5.7 × 10⁻⁹ m
Year of 90% of maximum height	36.68 years
Success-test window for the model (Step 2)	36.18 to 37.18 years

The random seed is fixed at 42. Step 1 itself has no randomness, so it gives the same results on every run.

How to run
In Google Colab (recommended)
Go to colab.research.google.com and choose File → Upload notebook, or open the notebook straight from this repository with File → Open notebook → GitHub.
Choose Runtime → Run all.
Figure 1 appears in the notebook. The saved copy, figure1_answer_sheet.png, is in the Files panel on the left.

Colab already has every package the notebook needs, so nothing needs installing.

On your own computer
bash
pip install -r requirements.txt
jupyter notebook capstone_step1.ipynb

Then run all cells in order.

Files
File	What it is
capstone_step1.ipynb	Step 1: the law, the answer sheet and the 90% year
figure1_answer_sheet.png	Figure 1 for report Section 3
requirements.txt	Python packages needed
README.md	This file
Sources for the constants
Planting height: the 20–40 cm plant height range in an Irish study of mechanised and manual Sitka spruce planting (core.ac.uk).
12 m at 15 years for yield class 24–30: Teagasc, Part one: Thinning of high-yielding Sitka spruce – an overview and results (teagasc.ie).
25 m at 34 years and 30 m at 45 years for yield class 24: Irish Farmers Journal, The advantages of letting your forest mature (farmersjournal.ie).
AI use

AI tools were used in this project, and each use is recorded in the AI-use log (report Appendix B). For Step 1, Claude drafted the notebook and this README. The author ran the notebook in Colab and checked the results against the exact formula.