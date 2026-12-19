// Fixture: a namespace, a class and a main.
#include <iostream>

namespace geo {
class Point {
public:
    int x = 0;
    int y = 0;
    int sum() const { return x + y; }
};
}

int main() {
    geo::Point p;
    p.x = 40;
    p.y = 2;
    std::cout << p.sum() << "\n";
}
