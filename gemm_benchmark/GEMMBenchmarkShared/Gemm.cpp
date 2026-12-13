#include <toml++/toml.h>
#include "Gemm.h"
#include "../../shared/ePrecision.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <limits>
#ifdef CMAKE_BUILD_DEBUG
    #include <algorithm>
#endif

template <class T>
Gemm<T>::Gemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Benchmark<T>(pFileTable)
{

    std::srand(std::time(0));

    this->vm = pFileTable["GEMM"]["dimensions"][0].value_or<int>(0);
    this->vn = pFileTable["GEMM"]["dimensions"][1].value_or<int>(0);
    this->vq = pFileTable["GEMM"]["dimensions"][2].value_or<int>(0);
    this->vPrec = pPrec;

}

template<class T>
void Gemm<T>::v_initialise() {

    this->vA = new T[this->vm * this->vn];
    this->vB = new T[this->vn * this->vq];
    this->vx = new T[this->vm * this->vq];

    for (unsigned int i = 0; i < this->vm * this->vn; i++)
    {

        /**
        Adapted random value generation from https://www.geeksforgeeks.org/cpp/generate-a-random-float-number-in-cpp/ with transformation from bounds of [0, RAND_MAX] for each
        individual value to bounds of [-RAND_MAX, RAND_MAX]. With the division between the two values of each given type, these should correspond subsequently to unconstrained values
        of either positive or negative sign of the given type. While this has not been practically seen, it is technically possible that this could lead to a value beyond the bounds
        of the given type. If this is the case, will re-iterate on this value until this is not the case. Do not expect this to occur frequently, but will incl
        */

        /// Type casting for static_cast as seen in https://cplusplus.com/articles/iG3hAqkS/.

        this->vA[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        while (std::isinf(this->vA[i])) {
            std::cerr << "Warning: Infinite value found, re-generating this randomised value in Matrix A." << std::endl;
            this->vA[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        }
    }

    for (unsigned int i = 0; i < this->vn * this->vq; i++)
    {

        this->vB[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);

        while (std::isinf(this->vB[i])) {
            std::cerr << "Warning: Infinite value found, re-generating this randomised value in Matrix A: " << std::endl;
            this->vB[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        }

    }

    #ifdef CMAKE_BUILD_DEBUG
        std::cout << *std::min_element(this->vA, &this->vA[this->vm * this->vn]) << " " << *std::max_element(this->vA, &this->vA[this->vm * this->vn]) << std::endl;
        std::cout << *std::min_element(this->vB, &this->vB[this->vn * this->vq]) << " " << *std::max_element(this->vB, &this->vB[this->vn * this->vq]) << std::endl;
    #endif


    this->v_write_to_file(this->vA, this->vm, this->vn, "A_Matrix");
    this->v_write_to_file(this->vB, this->vn, this->vq, "B_Matrix");

}

template<class T>
void Gemm<T>::v_write_to_file(const T* pMatrix, const int& pRow, const int& pCol, const std::string& pFilename)
{

    std::ofstream vFile(pFilename);

    if (vFile.good())
    {

        for (int i = 0; i < pRow; i++)
        {


            for (int j = 0; j < pCol; j++)
            {

                /// Method to print out the fixed-width Floating Point values as seen in https://stackoverflow.com/questions/76500128/cant-use-operator-with-stdfloat128-t-how-do-i-print-it.
                if (j < pCol - 1)
                {

                    vFile << " " << std::setprecision(std::numeric_limits<T>::max_digits10) << pMatrix[j * pRow + i] << ",";

                } else {

                    vFile << " " << std::setprecision(std::numeric_limits<T>::max_digits10) << pMatrix[j * pRow + i];

                }
            }

            vFile << std::endl;

        }

        vFile.close();

    } else {
        std::cout << "Matrix file writing failed for file name: " << pFilename << std::endl;
        return;
    }

}

template<class T>
void Gemm<T>::v_write_benchmark(std::ofstream& pFile)
{

    if (pFile.good())

    {

        pFile << "Wall time for solve: " << std::setprecision(std::numeric_limits<double>::max_digits10) << this->vTimeRequiredForSolve.count() << " ms" << std::endl;
        pFile.close();

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;

    }
}

template<class T>
void Gemm<T>::v_finalise() {
    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;
}

#include "Gemm.tcpp"
