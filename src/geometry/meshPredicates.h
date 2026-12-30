#pragma once
#include "geometry/mesh.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace geometry::detail {
    using Point = DirectX::XMFLOAT3;
    using Vec = std::array<double, 3>;
    inline Vec vec(Point v) { return { v.x, v.y, v.z }; }
    inline Vec operator-(Vec a, Vec b) { return { a[0]-b[0], a[1]-b[1], a[2]-b[2] }; }
    inline Vec cross(Vec a, Vec b) {
        return { a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0] };
    }
    inline double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
    inline int sign(double a) { return (a > 0) - (a < 0); }
    inline int dominant(Vec n) {
        int i = std::abs(n[0]) > std::abs(n[1]) ? 0 : 1;
        return std::abs(n[i]) > std::abs(n[2]) ? i : 2;
    }

    // Only the ambiguous cases need exact arithmetic. Inputs are binary32,
    // so x*y fits exactly in binary64, and x*y*z takes at most two terms.
    // Grow an expansion by preserving the rounding error of every addition.
    class ExactSum {
        double terms[48];
        int count = 0;
    public:
        void add(double value) {
            int kept = 0;
            for (int i = 0; i < count; ++i) {
                const double sum = value + terms[i];
                const double b = sum - value;
                const double error = (value - (sum-b)) + (terms[i]-b);
                if (error) terms[kept++] = error;
                value = sum;
            }
            if (value) terms[kept++] = value;
            count = kept;
        }
        void triple(double x, double y, double z) {
            const double xy = x*y;
            const double product = xy*z;
            add(std::fma(xy,z,-product));
            add(product);
        }
        void determinant(Vec a, Vec b, Vec c) {
            for (int i=0; i<3; ++i) {
                const int j=(i+1)%3, k=(i+2)%3;
                triple(a[i],b[j],c[k]);
                triple(-a[i],b[k],c[j]);
            }
        }
        int result() const { return count ? sign(terms[count-1]) : 0; }
    };

    // Signed orientation after dropping the selected coordinate.
    inline int orient2(Vec a, Vec b, Vec c, int axis) {
        const int u = (axis+1)%3, v = (axis+2)%3;
        const double l = (b[u]-a[u])*(c[v]-a[v]);
        const double r = (c[u]-a[u])*(b[v]-a[v]);
        if (std::abs(l-r) > 1e-14*(std::abs(l)+std::abs(r))) return sign(l-r);
        if (!l && !r) return 0;
        ExactSum sum;
        sum.add(a[u]*b[v]); sum.add(-a[v]*b[u]);
        sum.add(b[u]*c[v]); sum.add(-b[v]*c[u]);
        sum.add(c[u]*a[v]); sum.add(-c[v]*a[u]);
        return sum.result();
    }

    // Sign of the dot product of the triangle normal with (p-a).
    inline int orient3(Vec a, Vec b, Vec c, Vec p) {
        if (p==a || p==b || p==c) return 0;
        const Vec u=b-a, v=c-a, w=p-a;
        const double d=dot(cross(u,v),w);
        double bound=0;
        for (int i=0; i<3; ++i) {
            const int j=(i+1)%3, k=(i+2)%3;
            bound += std::abs(w[i])*(std::abs(u[j]*v[k])+std::abs(u[k]*v[j]));
        }
        if (std::abs(d) > 1e-14*bound) return sign(d);
        if (!bound) return 0;
        ExactSum sum;
        sum.determinant(b,c,p);
        sum.determinant(c,b,a);
        sum.determinant(c,a,p);
        sum.determinant(a,b,p);
        return sum.result();
    }

    inline bool sameSide(int a, int b, int c) {
        return (a>=0 && b>=0 && c>=0) || (a<=0 && b<=0 && c<=0);
    }
    inline bool inside(Vec p, Vec a, Vec b, Vec c, int axis) {
        return sameSide(orient2(a,b,p,axis), orient2(b,c,p,axis), orient2(c,a,p,axis));
    }
    inline bool crosses(Vec a, Vec b, Vec c, Vec d, int axis) {
        return orient2(a,b,c,axis)*orient2(a,b,d,axis)<0 &&
               orient2(c,d,a,axis)*orient2(c,d,b,axis)<0;
    }
}
