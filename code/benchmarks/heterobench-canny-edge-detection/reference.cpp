#include "typedefs.h"
void suite_canny_edge_detection(uint8_t image[256], uint8_t out[256]){
uint8_t blurred[256]={},direction[256]={},threshold[256]={};double intensity[256]={},thin[256]={};gaussian_filter(image,16,16,blurred);gradient_intensity_direction(blurred,16,16,intensity,direction);edge_thinning(intensity,direction,16,16,thin);double_thresholding(thin,16,16,100,40,threshold);hysteresis(threshold,16,16,out);
}
