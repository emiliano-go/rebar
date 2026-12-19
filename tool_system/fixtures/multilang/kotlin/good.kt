// Fixture: a data class, a function and a main.
data class Point(val x: Int, val y: Int)

fun sum(p: Point): Int = p.x + p.y

fun main() {
    println(sum(Point(40, 2)))
}
