#include "typedefs.h"
void suite_convolutional_neural_network(double image[256], double weights[1024], double bias[16], double filter[9], double out[16]){
double padded[324]={},conv[256]={},activation[256]={},pool[64]={},fc[16]={},exps[16]={};conv2d(image,filter,padded,0.1,1,1,16,16,3,3,conv);relu(conv,activation,256);max_pooling(activation,2,2,16,16,pool);dot_add(pool,weights,bias,fc,1,64,64,16);softmax(fc,exps,out,16);
}
