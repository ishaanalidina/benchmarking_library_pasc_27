#include "./ePrecision.h"


enum ePrecision evaluatePrecisionFromString(const char* pString)
{

    if (*pString == 's')
    {

        return ePrecision::f;

    } else if (*pString == 'd') {

        return ePrecision::d;

    }

    return ePrecision::unknown;


}

const char* evaluateStringFromEPrecision(const enum ePrecision& pEnum)
{

    switch (pEnum)
    {

        case 0:
            return "s";
        case 1:
            return "d";
    }
    return "unknown";

}