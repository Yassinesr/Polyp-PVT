# Paper figures (25 Dec 2026)

Both use the final FCT, `S3FUP_L80_s1` (Polyp-PVT, seed 1), and replace versions drawn with the discarded `S3LMUP_s1`.

- `fig1_bias_example.pdf`: ETIS image 59, vanilla `PVT_VANILLA_s1` against FCT (`make_fig1.py --image 59.png --zoom 1.75`). Chosen by the rule used before: among ETIS images whose polyp covers at least 2% of the frame (96), those where FCT lowers the mask change under both flips and vanilla's change is at or above its median (28); of these, the one at the 75th percentile of improvement. Vanilla 15.1% and 23.8%, FCT 2.4% and 1.7%.
- 31 Dec: a middle row was added, plain flips at three times the training (`PVT_FLIP3X_s1`): same image, chosen before this network existed. Drawn with a local copy of `make_fig1.py`.
- Over the 96 images FCT changes less than vanilla on 87 (median 3.0% against 5.5%). Source: `evidence/tables/cause.tsv`.
- The earlier example, image 27, does not suit the final FCT: 2.3% left-right but 34.1% upside-down, against vanilla's 20.0% and 24.0%.
- `fig2_method.pdf`: the method; probability maps are the final FCT's on Kvasir-SEG training image `cju30bmab08bi0835mvlr6e0r`.
- `fig3_ceiling.pdf`: main figure of the consistency story, Polyp-PVT index against training cost and against lambda ([CEILING_1288](../../research/reports/CEILING_1288.md)), drawn by `_tools/fig_ceiling.py`. Fig. 3 in the paper; the method is Fig. 2.
- `extra_dose_response.pdf`: preference for upright against the share of upside-down training images ([DOSE_RESPONSE_1288](../../research/reports/DOSE_RESPONSE_1288.md)), drawn by `_tools/fig_dose.py`. Not in the paper since 31 Dec; the result is in the text.
