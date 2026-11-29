using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;

namespace ComputerAlgebra
{
    /// <summary>
    /// 1D cubic Hermite lookup table storing interleaved (value, deriv * dx) pairs
    /// for fast C1 evaluation of smooth nonlinear device laws.
    /// </summary>
    public sealed class CubicHermiteLut
    {
        private readonly double[] data;
        private readonly double xMin;
        private readonly double xMax;
        private readonly double invDx;
        private readonly double lowVal;
        private readonly double lowDeriv;
        private readonly Func<double, double> hiVal;
        private readonly Func<double, double> hiDeriv;

        public CubicHermiteLut(
            double xMin,
            double xMax,
            int intervals,
            Func<double, double> valFn,
            Func<double, double> derivFn,
            double lowVal = 0.0,
            double lowDeriv = 0.0)
        {
            this.xMin = xMin;
            this.xMax = xMax;
            double dx = (xMax - xMin) / intervals;
            this.invDx = 1.0 / dx;
            this.lowVal = lowVal;
            this.lowDeriv = lowDeriv;
            this.hiVal = valFn;
            this.hiDeriv = derivFn;

            this.data = new double[2 * (intervals + 1)];
            for (int i = 0; i <= intervals; ++i)
            {
                double x = xMin + i * dx;
                data[2 * i] = valFn(x);
                data[2 * i + 1] = derivFn(x) * dx;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Eval(double x)
        {
            if (x <= xMin)
                return lowVal;
            if (x >= xMax)
                return hiVal(x);

            double u = (x - xMin) * invDx;
            int i = (int)u;
            double t = u - i;
            int idx = i << 1;
            double[] d = data;
            double y0 = d[idx];
            double m0 = d[idx + 1];
            double y1 = d[idx + 2];
            double m1 = d[idx + 3];
            double dy = y1 - y0;
            double c2 = 3.0 * dy - 2.0 * m0 - m1;
            double c3 = m0 + m1 - 2.0 * dy;
            return y0 + t * (m0 + t * (c2 + t * c3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double EvalDeriv(double x)
        {
            if (x <= xMin)
                return lowDeriv;
            if (x >= xMax)
                return hiDeriv(x);

            double u = (x - xMin) * invDx;
            int i = (int)u;
            double t = u - i;
            int idx = i << 1;
            double[] d = data;
            double y0 = d[idx];
            double m0 = d[idx + 1];
            double y1 = d[idx + 2];
            double m1 = d[idx + 3];
            double dy = y1 - y0;
            double c2 = 3.0 * dy - 2.0 * m0 - m1;
            double c3 = m0 + m1 - 2.0 * dy;
            return (m0 + t * (2.0 * c2 + t * (3.0 * c3))) * invDx;
        }
    }

    /// <summary>
    /// Symbolic 1-argument Function backed by a CubicHermiteLut, supporting
    /// constant folding, exact symbolic chain-rule differentiation, and direct
    /// inlined LINQ compilation.
    /// </summary>
    public sealed class HermiteLutFunction : Function
    {
        private static readonly Variable[] parameters = new[] { Variable.New("x") };
        public override IEnumerable<Variable> Parameters => parameters;

        public CubicHermiteLut Lut { get; }
        public bool IsDeriv { get; }
        public HermiteLutFunction Derivative { get; private set; }

        private HermiteLutFunction(string name, CubicHermiteLut lut, bool isDeriv) : base(name)
        {
            Lut = lut;
            IsDeriv = isDeriv;
        }

        public static HermiteLutFunction New(string name, CubicHermiteLut lut)
        {
            var fn = new HermiteLutFunction(name, lut, false);
            var dfn = new HermiteLutFunction(name + "_d", lut, true);
            fn.Derivative = dfn;
            dfn.Derivative = dfn;
            return fn;
        }

        public override bool CanCall(IEnumerable<Expression> Args)
        {
            return Args.Count() == 1 && Args.First() is Constant;
        }

        public override Expression Call(IEnumerable<Expression> Args)
        {
            double x = (double)Args.Single();
            return (Real)(IsDeriv ? Lut.EvalDeriv(x) : Lut.Eval(x));
        }
    }
}
