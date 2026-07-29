import { SignIn } from "@clerk/react";

export default function SignInPage() {
  return (
    <div className="sign-in-page">
      <SignIn routing="path" path="/sign-in" fallbackRedirectUrl="/upload" />
    </div>
  );
}
