"""
desc.: this program is a basic implementation of the Remez algorithm,
which is used to approximate functions with minimax polynomials.

refer: docs/minimax_polynomial_approximation.md
"""
import matplotlib.pyplot as plt
import numpy as np

def remez_algorithm(func, degree, interval, open_interval= False, precision= 1e-6, iterations= 10, n_points= 1001):

    # choose a set of n + 2 points on [a, b]; choosing Chebyshev nodes
    (a, b) = interval
    if open_interval:
        xs= (a+b)/2 - (b-a)/2 * np.cos( np.pi / (2*degree+4) * np.arange(1, 2*degree + 4, 2))
    else:
        xs= (a+b)/2 - (b-a)/2 * np.cos( np.pi / (degree+1) * np.arange(degree+2) )

    # GRID to measure the error of the learnt polynomial

    GRID = np.linspace(a, b, n_points)
    FGRID= func(GRID)
    NOISE= 100 * np.finfo(float).eps * np.abs(FGRID).max()
    SIGNS    = np.power(-1, np.arange(degree+2)) # (-1)^j

    #
    print("> ML")
    for i in range(iterations):
        # 1. solve the linear system: p(x_j) + (-1)^j*E = f(x_j)
        # i.e., A \cdot c = b
        # a. create A
        A= np.column_stack([
            np.vander(xs, degree+1, increasing= True),  # construct [1, x, x^2, ..., x^n]   
            SIGNS                                       # (-1)^j
        ])

        # b. solve for c
        c= np.linalg.solve(A, func(xs))
        coefficients, E = c[:-1], abs(c[-1])

        # 2. compute error over the domain
        # a. compute the approximations at GRID
        pGRID= np.polyval(coefficients[::-1], GRID)
        # b. compute error
        errors = FGRID - pGRID
        max_err= np.abs(errors).max()
        
        delta     = max_err - E
        rel_delta = delta / max_err if max_err > 0.0 else 0.0 
        print(f"\titer {i}, |E| {E}, max_error |e(x)| {max_err}, relative_error {rel_delta}")

        # c. do i have the desired accuracy?
        if delta <= max(NOISE, precision * max_err):
            break

        """
        3. update the set 'xs'

        objective: replace the domain 'xs' with (degree+2) points, where the error peaks with alternating signs
        """

        # get indices where error != 0
        idx  = np.flatnonzero(errors)

        """
        segregate the array 'idx' into subarrays, where all elements of a subarray have the same sign
        - each subarray is a group of [contiguous-]indices with the same-sign in errors
        """
        runs = np.split(idx,                                   # segregate the array 'idx' into subarrays, where all elements of a subarray have the same sign
                        np.where(                              # an array of indices where: sign[i] != sign[i-1] 
                            np.diff(np.sign(errors[idx])) != 0 # where do the signs alternate
                        )[0] + 1)
        
        # read the peak-error in each subarray
        peaks = [subarray[ np.argmax( np.abs(errors[subarray]) ) ] for subarray in runs]

        # if the no. of peaks > degree + 2, trim the interval
        while len(peaks) > degree + 2:
            # the array 'errors[peaks]' has alternating-peaks over the grid, e.g., +-+-+-+-+-
            abs_errors= np.abs(errors[peaks])

            # k = the point with the least error
            k, n = int(np.argmin(abs_errors)), len(peaks)
            
            # if k is at an end, delete that end
            if k == 0 or k == n-1:
                peaks.pop(k)
            # if k is an interior-point, but we can only delete 1 more point, delete an end; preserves the alternation
            elif n == degree + 3:
                peaks.pop(0 if abs_errors[0] < abs_errors[-1] else -1)
            # if k is an interior point && n >= degree + 4, then delete an alternating pair
            else:
                j= k-1 if abs_errors[k-1] < abs_errors[k+1] else k
                del peaks[j:j+2] 
            
        # update the interval
        xs= GRID[peaks]

    return (coefficients, max_err)


if __name__ == "__main__":

    # 0. init
    #  the function to approximate
    def func(x):
        return np.power(2, x)

    # global constants
    DEGREE  = 5
    INTERVAL= (0, 1)
    OPEN_INTERVAL= True
    PRECISION= 1e-6
    DECIMALS = int(abs(np.log10(1e-6)))
    # error-checks
    assert len(INTERVAL) == 2,  "error: len(INTERVAL) != 2"
    assert PRECISION < 1,       "error: PRECISION >= 1"
    assert DEGREE >= 0,         "error: DEGREE < 0"

    # 1. learn a polynomial
    (coefficients, max_err)= remez_algorithm(func, DEGREE, INTERVAL, OPEN_INTERVAL, PRECISION)
    
    # 2. showcase
    # the polynomial
    print("\n> Ans:")
    print(f"\tmax. error: {round(max_err * 1/PRECISION, DECIMALS)} * {PRECISION}")
    print("\tcoefficients: ", coefficients)

    # values at chosen points
    POINTS= np.array([INTERVAL[0], sum(INTERVAL) / len(INTERVAL), INTERVAL[-1]])
    fgrid = func(POINTS)
    pgrid = np.polyval(coefficients[::-1], POINTS)
    print(f"> Values at specific points:\n\tx\t: {POINTS}\nValues rounded-off to {DECIMALS} decimals\n\tf(x)\t: {np.round(fgrid, DECIMALS)}\n\tp(x)\t: {np.round(pgrid, DECIMALS)}")

    # the approximation over the interval
    GRID = np.linspace(*INTERVAL, 100)
    FGRID= func(GRID)
    PGRID= np.polyval(coefficients[::-1], GRID)

    fig, ax = plt.subplots(nrows= 2, ncols= 1)
    ax[0].plot(GRID, FGRID,         color= 'blue', linestyle= '--', label= 'f(x)')
    ax[0].plot(GRID, PGRID,         color= 'red',  linestyle= ':', label= 'p(x)')
    ax[1].plot(GRID, FGRID - PGRID, color= 'green',                label= 'e(x)')

    #fig.legend()
    ax[0].legend(loc= "upper left")
    ax[1].legend(loc= "best")

    plt.show()

