#include "typedefs.h"

// Original source: matmul.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include <iostream>
#include <math.h>

using namespace std;

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def matmul(x, y):
        if len(x.shape) == 3 and len(y.shape) == 3:
            output = np.zeros((x.shape[0], x.shape[1], y.shape[2]))
            for i in range(x.shape[0]):
                for j in range(x.shape[1]):
                    for k in range(y.shape[2]):
                        for l in range(x.shape[2]):
                            output[i, j, k] += x[i, j, l] * y[i, l, k]
            return output
        else:
            raise NotImplementedError("Not implemented yet for x.shape != 3 or y.shape != 3")
*/

void matmul(double *matmul_x, double *matmul_y, double *matmul_output, 
                int batch_size, int input_h, int input_w, int output_w) {
    // init matmul_output to 0
    for (int i = 0; i < batch_size * input_h * output_w; i++) {
        matmul_output[i] = 0;
    }
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < output_w; k++) {
                for (int l = 0; l < input_w; l++) {
                    matmul_output[i * input_h * output_w + j * output_w + k] += 
                    matmul_x[i * input_h * input_w + j * input_w + l] * 
                    matmul_y[i * input_w * output_w + l * output_w + k];
                }
            }
        }
    }
}


// Original source: softmax.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include <iostream>
#include <math.h>

using namespace std;

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def get_max(x, axis=-1, keepdims=True):
        if axis == -1 and keepdims == True:
            # init the max_x with np.-inf with the size of shape(x) except the last dimension (axis = -1)
            max_x = np.full(x.shape[:-1], -np.inf)
            # iterate over the last dimension of x
            for i in range(x.shape[-1]):
                max_x = np.maximum(max_x, x[..., i])
            # add the last dimension to max_x
            max_x = np.expand_dims(max_x, axis=-1)
        else:
            raise NotImplementedError("Not implemented yet  for axis != -1 or keepdims != True")
        return max_x
*/

void get_max(double *get_max_x, double *get_max_max_x, 
                int batch_size, int input_h, int input_w, int axis, bool keepdims) {
    if (axis == -1 && keepdims == true) {
        // double *get_max_max_x = new double[batch_size * input_h];
        for (int i = 0; i < batch_size * input_h; i++) {
            get_max_max_x[i] = -INFINITY;
        }
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    get_max_max_x[i * input_h + j] = max(get_max_max_x[i * input_h + j], get_max_x[i * input_h * input_w + j * input_w + k]);
                }
            }
        }
    } else {
        cout << "Not implemented yet for axis != -1 or keepdims != True" << endl;
    }
}

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def get_sum(x, axis=-1, keepdims=True):
        if axis == -1 and keepdims == True:
            sum_x = np.zeros(x.shape[:-1])
            for i in range(x.shape[-1]):
                sum_x += x[..., i]
            sum_x = np.expand_dims(sum_x, axis=-1)
        else:
            raise NotImplementedError("Not implemented yet  for axis != -1 or keepdims != True")
        return sum_x
*/

void get_sum(double *get_sum_x, double *get_sum_sum_x, 
                int batch_size, int input_h, int input_w, int axis, bool keepdims) {
    if (axis == -1 && keepdims == true) {
        // double *get_sum_sum_x = new double[batch_size * input_h];
        for (int i = 0; i < batch_size * input_h; i++) {
            get_sum_sum_x[i] = 0;
        }
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    get_sum_sum_x[i * input_h + j] += get_sum_x[i * input_h * input_w + j * input_w + k];
                }
            }
        }
    } else {
        cout << "Not implemented yet for axis != -1 or keepdims != True" << endl;
    }
}

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def get_exp(x):
        exp_x = np.zeros(x.shape)
        for i in range(x.shape[-1]):
            exp_x[..., i] = np.exp(x[..., i])
        return exp_x
*/

void get_exp(double *get_exp_x, double *get_exp_output, int batch_size, int input_h, int input_w) {
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                get_exp_output[i * input_h * input_w + j * input_w + k] = exp(get_exp_x[i * input_h * input_w + j * input_w + k]);
            }
        }
    }
}

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def softmax(x, axis=-1):
        m = get_max(x, axis=axis, keepdims=True)
        exp_result = get_exp(x - m)
        l = get_sum(exp_result, axis=axis, keepdims=True)
        s = exp_result / l
        return s
*/

void softmax(double *softmax_x, double *softmax_output, 
             int batch_size, int input_h, int input_w, int axis) {
    double *softmax_m = new double[batch_size * input_h];
    double *x_minus_m = new double[batch_size * input_h * input_w];
    double *softmax_exp_result = new double[batch_size * input_h * input_w];
    double *softmax_l = new double[batch_size * input_h];
    
    get_max(softmax_x, softmax_m, batch_size, input_h, input_w, axis, true);
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                x_minus_m[i * input_h * input_w + j * input_w + k] = softmax_x[i * input_h * input_w + j * input_w + k] - softmax_m[i * input_h + j];
            }
        }
    }
    get_exp(x_minus_m, softmax_exp_result, batch_size, input_h, input_w);
    get_sum(softmax_exp_result, softmax_l, batch_size, input_h, input_w, axis, true);
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                softmax_output[i * input_h * input_w + j * input_w + k] = softmax_exp_result[i * input_h * input_w + j * input_w + k] / softmax_l[i * input_h + j];
            }
        }
    }
}

// Original source: transpose.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include <iostream>
#include <math.h>

using namespace std;

/* This is the Cpp implementation of the following Python code */
/* Here the input and output are 3D arraies */
/*
    def transpose(x, dim0=-2, dim1=-1):
        # implement the x.swapaxes(-2, -1) manually
        shape = list(x.shape)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        transpose_x = np.zeros(shape)
        for i in range(shape[0]):
            for j in range(shape[dim0]):
                for k in range(shape[dim1]):
                    transpose_x[i, j, k] = x[i, k, j]

        return transpose_x
*/

void transpose(double *transpose_x, double *transpose_output, 
                int batch_size, int input_h, int input_w, int dim0, int dim1) {
    if (dim0 == -2 && dim1 == -1) {
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    transpose_output[i * input_h * input_w + k * input_h + j] = 
                        transpose_x[i * input_h * input_w + j * input_w + k];
                }
            }
        }
    } else {
        cout << "Not implemented yet for dim0 != -2 or dim1 != -1" << endl;
    }
}

void suite_one_head_attention(double q[64], double k[64], double v[64], double out[64]){
double kt[64]={},scores[64]={},prob[64]={};transpose(k,kt,1,8,8,-2,-1);matmul(q,kt,scores,1,8,8,8);softmax(scores,prob,1,8,8,-1);matmul(prob,v,out,1,8,8,8);
}
