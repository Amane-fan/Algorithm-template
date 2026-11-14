template <i64 mod>
struct MInt {
    static_assert(mod > 1);

private:
    i64 x;

public:
    MInt() : x(0) {}
    MInt(i128 v) {
        v %= mod;
        if (v < 0) {
            v += mod;
        }
        x = v;
    }

    static constexpr i64 getMod() {
        return mod;
    }

    i64 val() const {
        return x;
    }

    explicit operator i64() const {
        return x;
    }

    MInt operator-() const {
        MInt res;
        res.x = x == 0 ? 0 : mod - x;
        return res;
    }

    MInt &operator+=(const MInt &v) {
        if (x >= mod - v.x) {
            x -= mod - v.x;
        } else {
            x += v.x;
        }
        return *this;
    }

    MInt &operator-=(const MInt &v) {
        if (x < v.x) {
            x += mod - v.x;
        } else {
            x -= v.x;
        }
        return *this;
    }

    MInt &operator*=(const MInt &v) {
        x = i128(x) * v.x % mod;
        return *this;
    }

    MInt pow(i64 n) const {
        assert(n >= 0);
        MInt a = *this, res = 1;
        for (; n > 0; n >>= 1, a *= a) {
            if (n & 1) {
                res *= a;
            }
        }
        return res;
    }

    MInt inv() const {
        i128 a = x, b = mod, u = 1, v = 0;
        while (b != 0) {
            i128 q = a / b;
            a -= q * b;
            swap(a, b);
            u -= q * v;
            swap(u, v);
        }
        assert(a == 1);
        return MInt(u);
    }

    MInt &operator/=(const MInt &v) {
        return *this *= v.inv();
    }

    friend MInt operator+(MInt a, const MInt &b) {
        return a += b;
    }

    friend MInt operator-(MInt a, const MInt &b) {
        return a -= b;
    }

    friend MInt operator*(MInt a, const MInt &b) {
        return a *= b;
    }

    friend MInt operator/(MInt a, const MInt &b) {
        return a /= b;
    }

    friend bool operator==(const MInt &a, const MInt &b) {
        return a.x == b.x;
    }

    friend bool operator!=(const MInt &a, const MInt &b) {
        return a.x != b.x;
    }

    friend istream &operator>>(istream &is, MInt &v) {
        i64 x;
        if (is >> x) {
            v = MInt(x);
        }
        return is;
    }

    friend ostream &operator<<(ostream &os, const MInt &v) {
        return os << v.x;
    }
};

constexpr i64 mod = 1000000000000000003LL;
using Z = MInt<mod>;
