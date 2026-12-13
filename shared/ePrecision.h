#ifndef E_PRECISION_H
#define E_PRECISION_H

#include <cstring>

/// TODO: Not sure if there is a better way to do this. This all works, but worth considering if there is a better implementation or better way to structure this.
/// TODO: Convert this to a .cpp file for the associated functions? Or should this just be a .cpp as this is not a series of headers.

enum ePrecision {
    f = 0,
    d = 1,
    unknown = -1
};

/// Modified method for converting the string to an enumeration seen in https://www.learncpp.com/cpp-tutorial/converting-an-enumeration-to-and-from-a-string/.

enum ePrecision evaluatePrecisionFromString(const char*);
const char* evaluateStringFromEPrecision(const enum ePrecision& pEnum);



#endif