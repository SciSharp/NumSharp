using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class LogarithmOracleTests
{
    // NumPy 2.5.4 on Windows, np.<op>(np.resize(np.array(points, dtype), 8193)).
    // Linux libm and vector dispatch can differ in the last bits. The unit
    // suite separately checks the exact original scalar bits on each host.
    private static readonly double[] Points = [1, 1.125, 1.5, 2, 3.75, 4, 5, 7, 10, 16, 24, 64, 100, 127, 128, 1024];

    [TestMethod]
    public void LogarithmsSinglePowersAndInterior()
    {
        var data = Enumerable.Range(0, 8193).Select(i => (float)Points[i % Points.Length]).ToArray();
        using var input = np.array(data);
        Check(np.log(input),
        [
            0.0f, 0.11778303980827332f, 0.40546509623527527f, 0.6931471824645996f,
            1.3217558860778809f, 1.3862943649291992f, 1.6094379425048828f, 1.9459102153778076f,
            2.3025851249694824f, 2.7725887298583984f, 3.178053855895996f, 4.158883094787598f,
            4.605170249938965f, 4.844187259674072f, 4.852030277252197f, 6.931471824645996f,
        ]);
        Check(np.log2(input),
        [
            0.0f, 0.1699250042438507f, 0.5849624872207642f, 1.0f,
            1.906890630722046f, 2.0f, 2.321928024291992f, 2.8073549270629883f,
            3.321928024291992f, 4.0f, 4.584962368011475f, 6.0f,
            6.643856048583984f, 6.98868465423584f, 7.0f, 10.0f,
        ]);
        Check(np.log10(input),
        [
            0.0f, 0.05115252360701561f, 0.1760912537574768f, 0.3010300099849701f,
            0.5740312933921814f, 0.6020600199699402f, 0.6989700198173523f, 0.8450980186462402f,
            1.0f, 1.2041200399398804f, 1.3802112340927124f, 1.8061800003051758f,
            2.0f, 2.1038036346435547f, 2.1072099208831787f, 3.0102999210357666f,
        ]);
        Check(np.log1p(input),
        [
            0.6931471824645996f, 0.7537717819213867f, 0.9162907600402832f, 1.0986123085021973f,
            1.5581445693969727f, 1.6094379425048828f, 1.7917594909667969f, 2.079441547393799f,
            2.397895336151123f, 2.8332133293151855f, 3.2188758850097656f, 4.174387454986572f,
            4.6151204109191895f, 4.852030277252197f, 4.859812259674072f, 6.932447910308838f,
        ]);

        static void Check(NDArray y, float[] expected)
        {
            using (y)
            {
                Assert.AreEqual(NPTypeCode.Single, y.typecode);
                var a = y.ToArray<float>();
                Assert.AreEqual(8193, a.Length);
                for (int i = 0; i < a.Length; i++)
                {
                    long want = BitConverter.SingleToInt32Bits(expected[i % expected.Length]);
                    long got = BitConverter.SingleToInt32Bits(a[i]);
                    long limit = OperatingSystem.IsWindows() || want == 0 ? 0 : 2;
                    Assert.IsTrue(got >= want - limit && got <= want + limit, $"Lane {i} returned {a[i]:R}");
                }
            }
        }
    }

    [TestMethod]
    public void LogarithmsDoublePowersAndInterior()
    {
        var data = Enumerable.Range(0, 8193).Select(i => (double)Points[i % Points.Length]).ToArray();
        using var input = np.array(data);
        Check(np.log(input),
        [
            0.0, 0.11778303565638346, 0.4054651081081644, 0.6931471805599453,
            1.3217558399823195, 1.3862943611198906, 1.6094379124341003, 1.9459101490553132,
            2.302585092994046, 2.772588722239781, 3.1780538303479458, 4.1588830833596715,
            4.605170185988092, 4.844187086458591, 4.852030263919617, 6.931471805599453,
        ]);
        Check(np.log2(input),
        [
            0.0, 0.16992500144231237, 0.5849625007211562, 1.0,
            1.9068905956085185, 2.0, 2.321928094887362, 2.807354922057604,
            3.321928094887362, 4.0, 4.584962500721156, 6.0,
            6.643856189774724, 6.9886846867721655, 7.0, 10.0,
        ]);
        Check(np.log10(input),
        [
            0.0, 0.05115252244738129, 0.17609125905568124, 0.3010299956639812,
            0.5740312677277188, 0.6020599913279624, 0.6989700043360189, 0.8450980400142568,
            1.0, 1.2041199826559248, 1.380211241711606, 1.806179973983887,
            2.0, 2.103803720955957, 2.1072099696478683, 3.010299956639812,
        ]);
        Check(np.log1p(input),
        [
            0.6931471805599453, 0.7537718023763802, 0.9162907318741551, 1.0986122886681098,
            1.55814461804655, 1.6094379124341003, 1.791759469228055, 2.0794415416798357,
            2.3978952727983707, 2.833213344056216, 3.2188758248682006, 4.174387269895637,
            4.61512051684126, 4.852030263919617, 4.859812404361672, 6.932447891572509,
        ]);

        static void Check(NDArray y, double[] expected)
        {
            using (y)
            {
                Assert.AreEqual(NPTypeCode.Double, y.typecode);
                var a = y.ToArray<double>();
                Assert.AreEqual(8193, a.Length);
                for (int i = 0; i < a.Length; i++)
                {
                    long want = BitConverter.DoubleToInt64Bits(expected[i % expected.Length]);
                    long got = BitConverter.DoubleToInt64Bits(a[i]);
                    long limit = OperatingSystem.IsWindows() || want == 0 ? 0 : 2;
                    Assert.IsTrue(got >= want - limit && got <= want + limit, $"Lane {i} returned {a[i]:R}");
                }
            }
        }
    }
}
