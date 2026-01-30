#include <iostream>
#include <iomanip>
#include <vector>
using namespace std;

// Function to convert grade to grade point
double gradeToPoint(string grade) {
    if (grade == "O") return 10.0;
    if (grade == "A+") return 9.0;
    if (grade == "A") return 8.0;
    if (grade == "B+") return 7.0;
    if (grade == "B") return 6.0;
    if (grade == "C") return 5.0;
    return 0.0; // F or invalid grade
}

int main() {
    int n;
    cout << "Enter number of courses: ";
    cin >> n;

    vector<string> courseName(n), grade(n);
    vector<int> credits(n);
    vector<double> gradePoints(n);

    double totalCredits = 0.0;
    double totalGradePoints = 0.0;

    cout << "\nEnter course details:\n";
    for (int i = 0; i < n; i++) {
        cout << "\nCourse " << i + 1 << ":\n";
        cout << "Course/Trade Name: ";
        cin >> courseName[i];

        cout << "Grade (O, A+, A, B+, B, C, F): ";
        cin >> grade[i];

        cout << "Credit Hours: ";
        cin >> credits[i];

        gradePoints[i] = gradeToPoint(grade[i]) * credits[i];

        totalCredits += credits[i];
        totalGradePoints += gradePoints[i];
    }

    double cgpa = totalGradePoints / totalCredits;

    // Display result
    cout << "\n---------------- CGPA REPORT ----------------\n";
    cout << left << setw(15) << "Course"
         << setw(10) << "Grade"
         << setw(10) << "Credits"
         << setw(15) << "Grade Points\n";

    for (int i = 0; i < n; i++) {
        cout << left << setw(15) << courseName[i]
             << setw(10) << grade[i]
             << setw(10) << credits[i]
             << setw(15) << gradePoints[i] << endl;
    }

    cout << "\nTotal Credits: " << totalCredits;
    cout << "\nTotal Grade Points: " << totalGradePoints;
    cout << fixed << setprecision(2);
    cout << "\nFinal CGPA: " << cgpa << endl;

    return 0;
}
