"""
Author: Kellyn Small
Description: This file contains 5 different scenarios which modify the original wildfire environment
(either modifying the starting helicopter coords or fire ignition point(s), or both). These scenarios serve as a way
to test my agents under different conditions

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

scenarios = {
    "default": {},
    "different_helicopter": {'helicopter_coord': [5, 5]},
    "different_ignition": {'ignition_points': [(100, 50)]},
    "two_ignitions": {'ignition_points': [(100, 50), (150, 100)]},
    "combined_helicopter_ignition": {'helicopter_coord': [5, 5], 'ignition_points': [(100, 50), (150, 100)]}
}