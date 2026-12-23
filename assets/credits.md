# Three encoders, one model · Film notes

The film illustrates an extension under development. It is separate from the released MedFrame-R1 models.

| Time | Route |
| --- | --- |
| 0–6 s | Each input follows the appropriate encoder into a common language model. |
| 6–12 s | A **simulated ECG** shows a quarter-second window across channels. |
| 12–18 s | The image route uses the Qwen3.5 vision tower and merger. The grid illustrates spatial patches. |
| 18–24 s | Sagittal MRI planes illustrate the spatial context available to nnFoundationViT. |
| 24–30 s | A second view of the X-ray shows the training label and reference box, rescaled to 0–1,000 in XYXY order. |

The boxes and labels illustrate supervision. No model prediction or clinical recommendation is shown.

The **NIH Clinical Center** provided the chest radiograph and reference annotation through [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC). The film includes resized views and graphic overlays. See the [attribution requirements](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest#license_and_attribution).

Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri and Ronald Summers. “ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.” IEEE CVPR, pp. 3462–3471, 2017.

The **University of North Carolina** provided the public-domain MRbrain volume, distributed through the [Stanford volume data archive](https://graphics.stanford.edu/data/voldata/). We adjusted the display window and rendered sagittal slices from this volume.

[Back to MedFrame-R1](../README.md)
