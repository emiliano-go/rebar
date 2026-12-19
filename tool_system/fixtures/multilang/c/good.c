/* Fixture: a struct, a function and a main. */
#include <stdio.h>

struct point {
    int x;
    int y;
};

static int manhattan(struct point p) {
    return p.x + p.y;
}

int main(void) {
    struct point p = {40, 2};
    printf("%d\n", manhattan(p));
    return 0;
}
