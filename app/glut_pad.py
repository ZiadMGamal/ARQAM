"""
OpenGL/GLUT drawing pad - graphics tool for data collection and exporting drawings to upload in the web app.

Owner   : M5 (Abdelrahman Mostafa)
Sources : lecture1 (GLUT, ChangeSize, GL_LINE_STRIP, menus), lecture2 (viewports)
"""
# TODO (M5):
#   [ ] glutInit / GLUT_DOUBLE | GLUT_RGB / glOrtho 2D
#   [ ] mouse + motion -> GL_LINE_STRIP with glLineWidth
#   [ ] keys: C clear, S save as training sample, E export PNG to demo/images, Q quit; right-click menu for label
#   [ ] glReadPixels -> np.flipud -> normalize_digit; 2nd viewport shows the 28x28 as GL_QUADS (what the model will see)
