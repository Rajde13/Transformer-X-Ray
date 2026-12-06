# Running the ablations on Kaggle's free GPU

Rebuild these files any time with `python scripts/make_kaggle_bundle.py`.

1. Sign in at kaggle.com. Under *Settings → Phone verification*, verify your phone (Kaggle requires it
   for GPU and Internet).
2. **Upload the code:** *Create → New Dataset*, drop in `transformer-xray-kaggle.zip`, name it
   `transformer-xray`, then *Create*. Keep it private.
3. **Upload the notebook:** *Create → New Notebook*, then *File → Import Notebook* and pick `ablations.ipynb`.
4. **Attach the data:** in the notebook's right panel, *Input → Add Input → Your Datasets → transformer-xray*.
5. **Settings** (right panel, *Session options*): *Accelerator → GPU T4 x2*, *Internet → On*.
   Avoid P100: recent PyTorch builds no longer support it.
6. Optional: run cells 1 and 2 by hand (about 2 minutes) to see the check pass.
7. *Save Version → Save & Run All (Commit) → Save*. It runs in the background. You can close the tab.
8. About 1 to 1.5 hours later, open the notebook's latest version, then *Output*, and download
   `ablation-results.zip`.
9. Put it in this `kaggle/` folder. Claude unpacks it into `runs/` and re-exports the site.
