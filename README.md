# ROBOP

**Training-free camera-to-robot pose estimation, evaluated on six robot arms under one protocol.**

ROBOP finds where a camera is relative to a robot arm from a single image, for any robot, with no calibration target and no robot-specific training. At a known joint configuration an arm is a rigid object whose geometry follows from its URDF, so ROBOP applies training-free BOP object pose estimators (NeMO, MegaPose, GigaPose, FoundPose) to it and compares them on six robots.

With refinement, the best generic estimator beats synthetically trained robot-specific models and trails only those fine-tuned on real images.

<p align="center">
  <img src="docs/pipeline_overview.png" width="80%" alt="Overview of the ROBOP pipeline: URDF and joint state become a posed mesh, templates and a detection, which feed NeMO, MegaPose, GigaPose and FoundPose">
</p>

## Code

The code is private while the accompanying paper is under review at ICRA 2027. A public release is planned with publication, together with its two components:

- **robot-renderer** renders multi-view templates with ground-truth poses and depth from a URDF and a joint configuration.
- **robot-detector** finds the arm in an image by matching SAM proposals against DINOv2 features of those templates.

Watch this repository to be notified when the code is published.

## Paper

**[Training-Free 6D Robot Pose Estimation with Neural Memory Objects](https://icra2026-rigorous-perception.github.io/pdf/jung2026a.pdf)**<br>
S. Jung\*, L. Klüpfel\*, T. Darius\*, R. Triebel, M. Durner (\* equal contribution)<br>
ICRA 2026 Workshop on Open Challenges for Rigorous Robot Perception, Vienna.

A follow-up paper is under review at ICRA 2027.

## Contact

ROBOP is the Master's thesis of Tjark Darius, written at the DLR Institute of Robotics and Mechatronics. Questions about the method or the results are welcome at [hello@tdarius.dev](mailto:hello@tdarius.dev). More on [tdarius.dev](https://www.tdarius.dev/#robop).
