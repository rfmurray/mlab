import numpy as np

def gabor(wavelength=16, angle=0, phase=0, scale=10, size=128):
    "create a gabor stimulus"
    
    # create coordinate matrices
    xy = np.arange(0, size) - np.floor(size/2)
    [xmat0, ymat0] = np.meshgrid(xy, -xy)
    
    # rotate coordinate matrices
    angle = angle * np.pi/180
    xmat = np.cos(angle) * xmat0 + np.sin(angle) * ymat0
    
    # create product of sinusoid and gaussian window
    cosmat = np.sin((2*np.pi*xmat/wavelength)-phase)
    windowmat = np.exp(-(xmat0**2 + ymat0**2)/(2*(scale**2)))
    return cosmat * windowmat
