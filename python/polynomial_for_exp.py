_= r"""Minimax polynomial approx. with degree 5, of 1 + f(x)*x \forall x \in [0, 1) where f(x)= (2**x-1)/x"""

# modules
import numpy as np
import matplotlib.pyplot as plt

# functions
def polynomial_approx(x):
    return 1 + x * (
      0.693147182464599609375 + x * (
        0.240226924419403076171875 + x * (
          5.54977990686893463134765625e-2 + x * (
            9.6477605402469635009765625e-3 + x * (
              1.27395358867943286895751953125e-3 + x * 
                2.06366486963815987110137939453125e-4)))))

def check_f32():
    print("\nQ. Are the coefficients in float32_t?")
    coefficients= [2.06366486963815987110137939453125e-4, 1.27395358867943286895751953125e-3, 9.6477605402469635009765625e-3, 5.54977990686893463134765625e-2, 0.240226924419403076171875, 0.693147182464599609375]
    (count, total) = (sum([np.float32(c) == c for c in coefficients]), len(coefficients))
    assert count == total, f"Ans. No, (count, total) : {count}, {total}"
    print(f"Ans. Yes, (count, total) : {count}, {total}")

if __name__ == "__main__":
    print(r"Program: Minimax polynomial approx. with degree 5, of 1 + f(x)*x \forall x \in [0, 1) where f(x)= (2**x-1)/x\n")

    # Q. Are the coefficients in float32_t?
    check_f32()

    # init
    xs= np.arange(0, 1, 0.01)
    ys= np.array(list(map(lambda x : 2**x, xs)))
    ps= np.array(list(map(lambda x : polynomial_approx(x), xs)))
    
    err= ys - ps

    # print metrics
    abs_err= np.abs(err)

    print(f"\nError:: max: {np.max(abs_err)}, mean: {np.mean(abs_err)}, std: {np.std(abs_err)}")

    # plot
    fig, ax= plt.subplots(nrows= 2, ncols= 1, figsize= (16, 8))
    ax[0].plot(xs, ys, color= "blue" , linestyle = "--")
    ax[0].plot(xs, ps, color= "red", linestyle = ":")
    ax[1].plot(xs, err)
    ax[0].set_title("y= 2^x")
    plt.show()

    print("Observation: This is not a minimax polynomial.")

    # Q. is absolute error < 2**-24?
    mabs_err, threshold = np.max(abs_err), 2**-24
    print("\n2**-24 ==", threshold)
    print("\nQ. is absolute error < 2**-24?")
    if threshold >= mabs_err:
        print("Yes, this polynomial will suffice")
    else:
        print("No, you require a higher-degree polyonomial")