import numpy as np

G = 9.81

# Kindsvater-Carter head correction, 0.003 ft (USBR Water Measurement Manual, ch. 7 sec. 6)
KH = 0.003 * 0.3048


def weir_factor(b, head):
    # the 2/3 sqrt(2g) b H^1.5 part of the rectangular weir equation
    return 2 / 3 * np.sqrt(2 * G) * np.asarray(b) * np.asarray(head) ** 1.5


def cd_from_q(q, b, head):
    return np.asarray(q) / weir_factor(b, head)


def q_from_cd(cd, b, head):
    return np.asarray(cd) * weir_factor(b, head)


def kindsvater_carter_cd(h_over_p):
    # USBR gives Ce = 3.220 + 0.4000 h1/p in ft^0.5/s for a full-width weir (L/B = 1).
    # Dividing by 2/3 sqrt(2g) in ft/s units turns it into the familiar 0.602 + 0.075 h/p.
    to_dimensionless = 2 / 3 * np.sqrt(2 * 32.174)
    return (3.220 + 0.4000 * np.asarray(h_over_p)) / to_dimensionless


def water_viscosity(temp_c):
    # kinematic viscosity of water, m2/s. Fit to standard table values, within ~1% for 0-40 C
    return 1.792e-6 / (1 + 0.0337 * temp_c + 0.000221 * temp_c**2)


def head_reynolds(head, temp_c=20.0):
    return np.sqrt(G * head) * head / water_viscosity(temp_c)
