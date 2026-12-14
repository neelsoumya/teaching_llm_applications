# Audio and vision models

- [Blog post on audion and vision models and `Gemma`](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4-12b)

- [Vision language action (VLA) models](https://neelsoumya.github.io/teaching_robots_navigation/LLM_robots.html#vision-language-action-vla-models)

- [🎮 💡 🛠️ See practicals in VLA models section with video](https://neelsoumya.github.io/teaching_robots_navigation/LLM_robots.html#vision-language-action-vla-models)


## Vision LLMs/VLMs and back to navigation

- _Recap_ diagram for architecture of robot navigation

- this is how we navigated and self localized without modern AI

![image](../images/navigation_diagram_v2.png)

- 🤔❓Can we use vision LLMs to detect landmarks and self localise?

- [📝 Paper to read](https://personalpages.surrey.ac.uk/w.wang/papers/Yuan%20et%20al_TMM_2025.pdf)

- some key plots from the paper above

![image](../images/vlms_1.png)

![image](../images/vlms_2.png)


- [Vision LLMs/VLMs to self localize](vision_llms_for_drone_landmark_detection_self_localization.md)


## Vision transformer (VIT)

- [Vision transformers](https://neelsoumya.github.io/teaching_robots_navigation/LLM_robots.html#vision-transformers)


- [🛝 Slides](https://cs231n.stanford.edu/slides/2026/lecture_8.pdf)

- [📹 video Stanford CS231n Vision Transformers](https://youtu.be/RQowiOF_FvQ?si=kCRox4AdfVVh0MFD&t=3882)

> 💡 Core idea of vision transformers: separate picture into patches

![image](images/vision_transformers.png)


## Do vision language models (VLMs) understand space?

- [Paper to read 📖 ](https://arxiv.org/pdf/2605.20448)

- `Model`: Qwen3-VL-8B-Thinking

- TODO: practical with this 
- TODO practical on activation patching, link to [mechanistic interpretability](explainableAI.md)and [here](week14_mechanistic_interpretability.md)


## 3D Vision Language Models (3D-VLM)

- [N3D-VLM](https://n3d-vlm.github.io/)

## Practicals

- [🛠️🎮 demo please 🙏 play around](VLM_as_noisy_landmark_sensor.html)

- 🎮 Practical

- see [`saa_dgl_attribute_extraction.ipynb`](https://github.com/neelsoumya/teaching_robots_navigation/blob/main/practicals/saa_dgl_attribute_extraction.ipynb)

- use images in [`practicals/saa_dgl_synthetic_images`](https://github.com/neelsoumya/teaching_robots_navigation/tree/main/practicals/saa_dgl_synthetic_images/gallery)

- Introduction to [_CLIP_](vit_and_clip_lecture.md)

- see [`saa_dgl_drone_navigation.ipynb`](https://github.com/neelsoumya/teaching_robots_navigation/blob/main/practicals/saa_dgl_drone_navigation.ipynb)

- fuse GPS and 📸 camera

- [`saa_dgl_gps_vision_fusion.ipynb`](https://github.com/neelsoumya/teaching_robots_navigation/blob/main/practicals/saa_dgl_gps_vision_fusion.ipynb)

- how can you use _CLIP_ like models to navigate a robot?

![image](../images/clip_robot.jpeg)

- [🛠️🎮 demo please 🙏 play around Practical](practicals/clip_navigation_demo.ipynb) 
