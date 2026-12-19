// Fixture: an interface, a class and a function.
interface Point {
  x: number;
  y: number;
}

export function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export class Path {
  points: Point[] = [];

  add(p: Point): this {
    this.points.push(p);
    return this;
  }
}

const p: Point = { x: 0, y: 0 };
const path = new Path().add(p).add({ x: 3, y: 4 });
console.log(distance(path.points[0], path.points[1]));
