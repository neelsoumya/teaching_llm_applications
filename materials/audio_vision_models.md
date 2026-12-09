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
