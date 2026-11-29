# Third-party references

The project is an independent implementation. It uses the following upstream
work as a behavioral reference and will preserve any copied license headers if
code is later vendored.

- Fsoft-AIC/LGD, MIT License:
  https://github.com/Fsoft-AIC/LGD
- Grasp-Anything++, MIT License and access form:
  https://airvlab.github.io/grasp-anything/docs/download/
- Language-driven Grasp Detection, CVPR 2024:
  https://openaccess.thecvf.com/content/CVPR2024/html/Vuong_Language-driven_Grasp_Detection_CVPR_2024_paper.html
- OpenAI CLIP:
  https://github.com/openai/CLIP

The intended reuse from LGD is limited to understanding the dataset layout,
coordinate conventions, dense grasp targets, and evaluation protocol. The
training framework and SGF-Grasp model are implemented in this repository.
