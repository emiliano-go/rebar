// Fixture: functions, a class and a runnable tail.
function add(a, b) {
  return a + b;
}

class Counter {
  constructor() {
    this.n = 0;
  }
  bump() {
    this.n += 1;
    return this.n;
  }
}

const double = (x) => x * 2;

console.log(add(1, 2), double(3), new Counter().bump());
