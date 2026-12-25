# Declaration of tools used

This file repeats the appendix of the paper (Requirement 5).

**Generative AI.** Claude (Anthropic), used through the claude.ai application, is the only
generative AI tool used in this project. It was used for:

* **Preparation.** Drafting the 200-word proposal from my description of the project, and writing
  explanatory notes on pairs trading and cointegration that I used to study the topic.
* **Code.** I wrote the original pipeline (stages 01-07); Claude helped debug it. In the final
  version, Claude
  1. moved the functions shared by two stages into `code/helpers.py`;
  2. found and fixed an unstable ordering of the stocks before clustering (built from a Python
     set, so clusters changed between runs) and a pandas 3 incompatibility in `04_events.py`;
  3. wrote `code/03b_cluster_robustness.py`;
  4. rewrote `code/05_models.py` and `code/06_trading.py` so that trading uses only out-of-sample
     predictions, with an embargo and a threshold fixed on training data;
  5. wrote `code/07_make_figures.py`, `code/08_make_tables.py`, the notebooks and the README.

  I asked for each change, reviewed it and re-ran the pipeline.
* **Writing.** Claude drafted the paper in English from my results, my earlier French report and my
  instructions; I reviewed and edited it, and checked every number against the outputs of the code,
  from which they are generated automatically.

**Other code.** No code was copied from other repositories, articles, forums or students. The SIAM
class file (`paper/siamart171218.cls`) and bibliography style (`paper/siamplain.bst`) come from the
template provided for the course. Published libraries are used as intended.
