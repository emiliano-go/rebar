// Fixture: a class with a method and a main.
public class Good {
    private int total;

    public int add(int v) {
        total += v;
        return total;
    }

    public static void main(String[] args) {
        System.out.println(new Good().add(42));
    }
}
