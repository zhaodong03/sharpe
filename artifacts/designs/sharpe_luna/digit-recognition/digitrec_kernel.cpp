#include "typedefs.h"

static int popcount(DigitType x)
{
    const DigitType m1 = 0x5555555555555555ULL;
    const DigitType m2 = 0x3333333333333333ULL;
    const DigitType m4 = 0x0f0f0f0f0f0f0f0fULL;

    x -= (x >> 1) & m1;
    x = (x & m2) + ((x >> 2) & m2);
    x = (x + (x >> 4)) & m4;
    x += x >> 8;
    x += x >> 16;
    x += x >> 32;
    return (int)(x & 0x7fULL);
}

static void update_knn(const DigitType train_inst[DIGIT_WIDTH],
                       const DigitType test_inst[DIGIT_WIDTH],
                       int dists[K_CONST], int labels[K_CONST], int label)
{
    int dist = 0;
    for (int i = 0; i < DIGIT_WIDTH; ++i) {
        DigitType diff = test_inst[i] ^ train_inst[i];
        dist += popcount(diff);
    }

    int max_dist = 0;
    int max_dist_id = K_CONST + 1;
    for (int k = 0; k < K_CONST; ++k) {
        if (dists[k] > max_dist) {
            max_dist = dists[k];
            max_dist_id = k;
        }
    }

    if (dist < max_dist) {
        dists[max_dist_id] = dist;
        labels[max_dist_id] = label;
    }
}

static LabelType knn_vote(const int labels[K_CONST])
{
    int max_vote = 0;
    LabelType max_label = 0;
    int votes[10] = {0};

    for (int i = 0; i < K_CONST; ++i)
        ++votes[labels[i]];

    for (int i = 0; i < 10; ++i) {
        if (votes[i] > max_vote) {
            max_vote = votes[i];
            max_label = (LabelType)i;
        }
    }
    return max_label;
}

#pragma ACCEL kernel
void digitrec_kernel(const DigitType training_set[NUM_TRAINING * DIGIT_WIDTH],
                     const DigitType test_set[NUM_TEST * DIGIT_WIDTH],
                     LabelType results[NUM_TEST])
{
    int dists[K_CONST];
    int labels[K_CONST];

#pragma HLS unroll factor=2
    for (int t = 0; t < NUM_TEST; ++t) {
        for (int i = 0; i < K_CONST; ++i) {
            dists[i] = 256;
            labels[i] = 0;
        }

        for (int i = 0; i < NUM_TRAINING; ++i) {
            update_knn(&training_set[i * DIGIT_WIDTH],
                       &test_set[t * DIGIT_WIDTH],
                       dists, labels, i / CLASS_SIZE);
        }
        results[t] = knn_vote(labels);
    }
}
