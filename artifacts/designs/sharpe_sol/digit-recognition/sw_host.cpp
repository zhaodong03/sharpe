#include "typedefs.h"

void digitrec_kernel(const DigitType training_set[NUM_TRAINING * DIGIT_WIDTH],
                     const DigitType test_set[NUM_TEST * DIGIT_WIDTH],
                     LabelType results[NUM_TEST]);

void DigitRec_sw(const DigitType training_set[NUM_TRAINING * DIGIT_WIDTH],
                 const DigitType test_set[NUM_TEST * DIGIT_WIDTH],
                 LabelType results[NUM_TEST])
{
    digitrec_kernel(training_set, test_set, results);
}
