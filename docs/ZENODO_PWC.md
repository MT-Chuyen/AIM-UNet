# Zenodo DOI + Papers with Code

## Zenodo DOI (from GitHub Release `v1.0.0`)

1. Go to https://zenodo.org and sign in (ORCID / GitHub).
2. **GitHub → Zenodo** link: https://zenodo.org/account/settings/github/
3. Enable repository **`MT-Chuyen/AIM-UNet`**.
4. On GitHub, open **Releases → v1.0.0** (or create/retag) so Zenodo archives the snapshot.
5. Zenodo creates a DOI like `10.5281/zenodo.xxxxxxx`.
6. Paste the DOI into:
   - `CITATION.cff` → `identifiers`
   - `README.md` badge: `[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXX.svg)](https://doi.org/10.5281/zenodo.XXXX)`
   - `model_card.md` citation block

Concept DOI (always latest) vs version DOI (`v1.0.0`) — use the **version DOI** in the paper.

## Papers with Code

1. Create / claim paper on https://paperswithcode.com (after arXiv is public).
2. Add code link: `https://github.com/MT-Chuyen/AIM-UNet`
3. Add results on **BUSI** (Dice / IoU from README).
4. Optional: add `.paperswithcode.yml` in repo root (already started as `paperswithcode.yml`).

## Hugging Face model card

```bash
huggingface-cli login
huggingface-cli upload MT-Chuyen/AIM-UNet model_card.md README.md --repo-type model
# then upload fold weights or link to GitHub Release in the card
```
